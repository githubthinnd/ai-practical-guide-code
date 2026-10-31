"""Reproduce every number printed in the chapter "Statistical inference and information theory"."""
import math
import re
import random
import unittest
from pathlib import Path

from aiguide import statistics as st

BH_P = [0.001, 0.004, 0.009, 0.017, 0.041, 0.060, 0.074, 0.205, 0.212, 0.216]


class TestEstimation(unittest.TestCase):
    def test_standard_error_and_intervals(self):
        self.assertAlmostEqual(st.prop_se(0.12, 400), 0.016248, places=6)
        lo, hi = st.wald_ci(48, 400)
        self.assertAlmostEqual(lo, 0.088154, places=6)
        self.assertAlmostEqual(hi, 0.151846, places=6)
        # The book prints z = 1.96; with the printed SE this reproduces the printed half-width.
        self.assertAlmostEqual(1.96 * 0.016248, 0.031846, places=6)
        self.assertAlmostEqual(0.12 - 0.031846, 0.088154, places=6)
        lo, hi = st.wilson_ci(48, 400)
        self.assertAlmostEqual(lo, 0.091715, places=6)
        self.assertAlmostEqual(hi, 0.155514, places=6)

    def test_sampling_distribution_simulation(self):
        m, sd = st.sampling_distribution(0.12, 400, 5000)
        self.assertAlmostEqual(m, 0.120025, places=6)
        self.assertAlmostEqual(sd, 0.016244, places=6)

    def test_exact_coverage(self):
        cases = {(400, 0.12): (0.9501, 0.9461), (20, 0.05): (0.6389, 0.9245),
                 (50, 0.02): (0.6354, 0.9216), (100, 0.5): (0.9431, 0.9431)}
        for (n, p), (wald, wilson) in cases.items():
            self.assertAlmostEqual(st.exact_coverage(st.wald_ci, n, p), wald, places=4)
            self.assertAlmostEqual(st.exact_coverage(st.wilson_ci, n, p), wilson, places=4)

    def test_wald_collapses_at_zero_successes(self):
        # With p = 0.05 and n = 20, k = 0 happens with probability 0.95^20 and gives [0, 0].
        self.assertEqual(st.wald_ci(0, 20), (0.0, 0.0))
        self.assertAlmostEqual(0.95 ** 20, 0.358486, places=6)

    def test_coverage_curve(self):
        wald = st.coverage_curve(st.wald_ci, 20)
        wilson = st.coverage_curve(st.wilson_ci, 20)
        grid = st.COVERAGE_GRID
        # The saw-tooth quoted in the text: one step in p, a drop of more than 11 points.
        self.assertAlmostEqual(wald[grid.index(0.14)], 0.9357, places=4)
        self.assertAlmostEqual(wald[grid.index(0.15)], 0.8185, places=4)
        self.assertEqual(sum(c < 0.93 for c in wald), 74)
        self.assertEqual(sum(c < 0.93 for c in wilson), 10)
        self.assertAlmostEqual(min(wilson), 0.9245, places=4)
        middle = [c for p, c in zip(grid, wald) if 0.2 <= p <= 0.8]
        self.assertAlmostEqual(min(middle), 0.8811, places=4)

    def test_figure_coordinates_match_code(self):
        # The coverage figure is typed into both editions; every point must come from the code.
        curves = {"wald": st.coverage_curve(st.wald_ci, 20),
                  "wilson": st.coverage_curve(st.wilson_ci, 20)}
        chapter = Path(__file__).resolve().parents[2] / "book/parts/mathematics/statistics-information"
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for name, values in curves.items():
                block = re.search(r"%% coverage:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name} curve not found")
                points = [tuple(map(float, xy.split(",")))
                          for xy in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([p for p, _ in points], st.COVERAGE_GRID)
                for (_, got), want in zip(points, values):
                    self.assertAlmostEqual(got, want, delta=0.0005)

    def test_clustered_bootstrap(self):
        # Customer level variance 1, transaction noise variance 1, 20 customers x 10 transactions.
        true_var_of_mean = (1 + 1 / 10) / 20
        naive_var_of_mean = 2 / 200
        self.assertAlmostEqual(true_var_of_mean, 0.055)
        self.assertAlmostEqual(true_var_of_mean / naive_var_of_mean, 5.5)
        self.assertAlmostEqual(math.sqrt(5.5), 2.345208, places=6)
        self.assertEqual(st.clustered_bootstrap_coverage(), (0.57, 0.93))

    def test_bootstrap(self):
        rng = random.Random(7)
        data = [rng.lognormvariate(5, 1) for _ in range(40)]
        self.assertAlmostEqual(st.median(data), 82.70, places=2)
        self.assertAlmostEqual(sum(data) / 40, 156.92, places=2)
        lo, hi = st.bootstrap_ci(data, st.median)
        self.assertAlmostEqual(lo, 70.26, places=2)
        self.assertAlmostEqual(hi, 174.17, places=2)
        self.assertAlmostEqual(math.exp(5), 148.41, places=2)
        self.assertAlmostEqual(st.bootstrap_median_coverage(), 0.953333, places=6)


class TestHypothesisTests(unittest.TestCase):
    def test_one_sided_z(self):
        z, p = st.z_test_prop(48, 400, 0.10)
        self.assertAlmostEqual(z, 1.333333, places=6)
        self.assertAlmostEqual(p, 0.091211, places=6)
        self.assertAlmostEqual(math.sqrt(0.1 * 0.9 / 400), 0.015, places=12)

    def test_null_given_significant(self):
        self.assertAlmostEqual(st.prob_h0_given_significant(0.1, 0.05, 0.8), 0.36)
        self.assertAlmostEqual(0.9 * 0.05, 0.045)
        self.assertAlmostEqual(0.1 * 0.8, 0.08)

    def test_multiple_testing(self):
        self.assertAlmostEqual(st.fwer(20, 0.05), 0.641514, places=6)
        self.assertEqual(st.benjamini_hochberg(BH_P), [0, 1, 2, 3])
        self.assertEqual([i for i, p in enumerate(BH_P) if p <= 0.05 / 10], [0, 1])


class TestABTests(unittest.TestCase):
    def test_two_proportion_test(self):
        d, z, p = st.two_prop_test(500, 10000, 560, 10000)
        self.assertAlmostEqual(d, 0.006, places=12)
        self.assertAlmostEqual(z, 1.893753, places=6)
        self.assertAlmostEqual(p, 0.058258, places=6)
        self.assertAlmostEqual(math.sqrt(0.053 * 0.947 * 2 / 10000), 0.003168, places=6)

    def test_sample_size(self):
        self.assertEqual(st.sample_size_per_arm(0.05, 0.055), 31231)
        self.assertAlmostEqual((1.959964 + 0.841621) ** 2, 7.848879, places=5)
        self.assertAlmostEqual(0.05 * 0.95 + 0.055 * 0.945, 0.099475, places=12)

    def test_peeking(self):
        self.assertEqual(st.peeking_false_positive_rate(), (0.0425, 0.187))


class TestInformation(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(st.entropy([0.5, 0.5]), 1.0)
        self.assertAlmostEqual(st.entropy([0.9, 0.1]), 0.468996, places=6)

    def test_cross_entropy_three_classes(self):
        ce = [st.cross_entropy(p, q) for p, q in zip(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]])]
        for got, want in zip(ce, [0.356675, 0.510826, 0.510826]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(sum(ce) / 3, 0.459442, places=6)

    def test_cross_entropy_identity(self):
        p, q = [0.5, 0.3, 0.2], [0.4, 0.4, 0.2]
        self.assertAlmostEqual(st.entropy(p, math.e), 1.029653, places=6)
        self.assertAlmostEqual(st.cross_entropy(p, q), 1.054920, places=6)
        self.assertAlmostEqual(st.kl(p, q), 0.025267, places=6)
        self.assertAlmostEqual(st.kl(q, p), 0.025815, places=6)
        self.assertAlmostEqual(st.entropy(p, math.e) + st.kl(p, q), st.cross_entropy(p, q), places=12)

    def test_cross_entropy_underflow(self):
        # Pitfall: logits (0, 800) with class 0 correct. The softmax probability underflows to 0.
        logits = [0.0, 800.0]
        shifted = [math.exp(z - max(logits)) for z in logits]          # the "stable" softmax
        self.assertEqual(shifted[0] / sum(shifted), 0.0)
        with self.assertRaises(ValueError):                             # log 0
            math.log(shifted[0] / sum(shifted))
        top = max(logits)
        log_q = logits[0] - (top + math.log(sum(math.exp(z - top) for z in logits)))
        self.assertAlmostEqual(-log_q, 800.0, places=9)

    def test_mutual_information(self):
        self.assertAlmostEqual(st.mutual_information([[0.4, 0.1], [0.1, 0.4]]), 0.278072, places=6)
        self.assertAlmostEqual(st.mutual_information([[0.25, 0.25], [0.25, 0.25]]), 0.0)
        self.assertAlmostEqual(st.entropy([0.8, 0.2]), 0.721928, places=6)
        self.assertAlmostEqual(1 - st.entropy([0.8, 0.2]), 0.278072, places=6)

    def test_zero_correlation_positive_information(self):
        pairs = [(-1, 1, 1 / 3), (0, 0, 1 / 3), (1, 1, 1 / 3)]
        self.assertAlmostEqual(st.correlation(pairs), 0.0)
        mi = st.mutual_information([[1 / 3, 0], [0, 1 / 3], [1 / 3, 0]])
        self.assertAlmostEqual(mi, 0.918296, places=6)
        self.assertAlmostEqual(st.entropy([1 / 3, 2 / 3]), 0.918296, places=6)


class TestSimpson(unittest.TestCase):
    def test_reversal(self):
        a = {"new": (60, 200), "loyal": (720, 800)}
        b = {"new": (280, 800), "loyal": (190, 200)}
        rate = lambda k, n: k / n                                      # noqa: E731
        self.assertLess(rate(*a["new"]), rate(*b["new"]))            # 0.30 < 0.35
        self.assertLess(rate(*a["loyal"]), rate(*b["loyal"]))        # 0.90 < 0.95
        self.assertAlmostEqual(rate(780, 1000), 0.78)
        self.assertAlmostEqual(rate(470, 1000), 0.47)


class TestAgainstScipy(unittest.TestCase):
    def test_tests_and_intervals(self):
        try:
            from scipy import stats
            from statsmodels.stats.proportion import proportion_confint  # noqa: F401
        except ImportError:
            try:
                from scipy import stats
            except ImportError:
                self.skipTest("scipy not installed; run `make venv`")
        self.assertAlmostEqual(stats.norm.sf(1.3333333333333333), st.z_test_prop(48, 400, 0.10)[1])
        r = stats.binomtest(48, 400).proportion_ci(confidence_level=0.95, method="wilson")
        lo, hi = st.wilson_ci(48, 400)
        self.assertAlmostEqual(r.low, lo, places=10)
        self.assertAlmostEqual(r.high, hi, places=10)
        self.assertAlmostEqual(stats.entropy([0.5, 0.3, 0.2], [0.4, 0.4, 0.2]), st.kl([0.5, 0.3, 0.2], [0.4, 0.4, 0.2]))


if __name__ == "__main__":
    unittest.main()
