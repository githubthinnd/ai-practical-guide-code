"""Reproduce every number printed in the chapter "Probability for Machine Learning"."""
import math
import random
import re
import unittest
from pathlib import Path

from aiguide import probability as pr

REVENUE = ((0, 100, 500), (0.7, 0.2, 0.1))
FIGURE_N = list(range(10, 210, 10))


class TestProbabilitySpaces(unittest.TestCase):
    def test_two_dice(self):
        outcomes = [(a, b) for a in range(1, 7) for b in range(1, 7)]
        self.assertEqual(sum(a + b == 7 for a, b in outcomes), 6)
        self.assertEqual(sum(a + b >= 10 for a, b in outcomes), 6)
        self.assertAlmostEqual(6 / 36, 0.166667, places=6)

    def test_density_can_exceed_one(self):
        # Uniform on [0, 0.5]: density 2, yet the probability of the whole interval is 1.
        self.assertEqual(1 / 0.5, 2.0)
        self.assertEqual(2.0 * 0.5, 1.0)


class TestBayes(unittest.TestCase):
    def test_chain_rule(self):
        self.assertAlmostEqual(pr.chain_rule([0.2, 0.5, 0.3]), 0.03)

    def test_medical_test(self):
        p1 = pr.posterior(0.01, 0.9, 0.95)
        self.assertAlmostEqual(p1, 0.153846, places=6)
        self.assertAlmostEqual(0.01 * 0.9, 0.009)
        self.assertAlmostEqual(0.99 * 0.05, 0.0495)
        self.assertAlmostEqual(0.009 + 0.0495, 0.0585)
        f = pr.natural_frequencies(10000, 0.01, 0.9, 0.95)
        self.assertAlmostEqual(f["sick"], 100)
        self.assertAlmostEqual(f["sick_pos"], 90)
        self.assertAlmostEqual(f["healthy"], 9900)
        self.assertAlmostEqual(f["healthy_pos"], 495)
        self.assertAlmostEqual(90 / 585, p1, places=12)
        # A second, conditionally independent positive test.
        # Second test on the 585 people who tested positive: counts stay exact.
        self.assertAlmostEqual(90 * 0.9, 81)
        self.assertAlmostEqual(495 * 0.05, 24.75)
        self.assertAlmostEqual(81 + 24.75, 105.75)
        self.assertAlmostEqual(81 / 105.75, 0.765957, places=6)
        self.assertAlmostEqual(pr.posterior(p1, 0.9, 0.95), 81 / 105.75, places=12)

    def test_fraud_alerts(self):
        self.assertAlmostEqual(pr.posterior(0.001, 0.99, 0.99), 0.090164, places=6)
        f = pr.natural_frequencies(100000, 0.001, 0.99, 0.99)
        self.assertAlmostEqual(f["sick_pos"], 99)
        self.assertAlmostEqual(f["healthy_pos"], 999)
        self.assertAlmostEqual(99 / (99 + 999), 0.090164, places=6)


class TestMoments(unittest.TestCase):
    def test_revenue(self):
        mean, var = pr.moments(*REVENUE)
        self.assertAlmostEqual(mean, 70)
        self.assertAlmostEqual(0.2 * 100 ** 2 + 0.1 * 500 ** 2, 27000)
        self.assertAlmostEqual(var, 22100)
        self.assertAlmostEqual(math.sqrt(var), 148.66, places=2)

    def test_dot_product_scaling(self):
        raw, scaled = pr.dot_product_variance(64)
        self.assertAlmostEqual(raw, 63.97, places=2)
        self.assertAlmostEqual(scaled, 1.000, places=3)


class TestDistributions(unittest.TestCase):
    def test_poisson_and_binomial(self):
        self.assertAlmostEqual(pr.poisson_pmf(0, 3), 0.049787, places=6)
        self.assertAlmostEqual(1 - pr.poisson_tail(6, 3), 0.916082, places=6)
        self.assertAlmostEqual(pr.poisson_tail(6, 3), 0.083918, places=6)
        self.assertAlmostEqual(pr.binomial_pmf(0, 1000, 0.003), 0.049563, places=6)
        self.assertAlmostEqual(1 - pr.binomial_pmf(0, 20, 0.05), 0.641514, places=6)

    def test_normal(self):
        for k, want in ((1, 0.682689), (2, 0.954500), (3, 0.997300)):
            self.assertAlmostEqual(pr.Z.cdf(k) - pr.Z.cdf(-k), want, places=6)
        self.assertAlmostEqual(1 - pr.Z.cdf((40 - 30) / 5), 0.022750, places=6)
        mean, var = pr.normal_conditional((0, 0), ((1, 0.8), (0.8, 1)), 1.0)
        self.assertAlmostEqual(mean, 0.8)
        self.assertAlmostEqual(var, 0.36)

    def test_exponential_family(self):
        eta, a, mean = pr.bernoulli_natural(0.8)
        self.assertAlmostEqual(eta, math.log(4))
        self.assertAlmostEqual(eta, 1.386294, places=6)
        self.assertAlmostEqual(a, math.log(5))
        self.assertAlmostEqual(a, 1.609438, places=6)
        self.assertAlmostEqual(mean, 0.8)
        # A'(eta) by a central finite difference equals the mean.
        h = 1e-6
        d = (math.log1p(math.exp(eta + h)) - math.log1p(math.exp(eta - h))) / (2 * h)
        self.assertAlmostEqual(d, 0.8, places=8)


class TestLimitTheorems(unittest.TestCase):
    def test_clt_example(self):
        self.assertAlmostEqual(math.sqrt(22100 / 100), 14.866, places=3)
        self.assertAlmostEqual(30 / 14.866, 2.018, places=3)
        self.assertAlmostEqual(pr.clt_mean_tail(70, 22100, 100, 100), 0.021795, places=6)
        self.assertAlmostEqual(pr.exact_mean_tail(*REVENUE, 100, 100), 0.025756, places=6)
        self.assertAlmostEqual(pr.clt_mean_tail(70, 22100, 200, 100), 0.002159, places=6)
        self.assertAlmostEqual(pr.exact_mean_tail(*REVENUE, 200, 100), 0.003350, places=6)
        self.assertAlmostEqual(pr.clt_mean_tail(70, 22100, 10, 100), 0.261687, places=6)
        self.assertAlmostEqual(pr.exact_mean_tail(*REVENUE, 10, 100), 0.240046, places=6)

    def test_chebyshev(self):
        # P(|mean - 70| >= 30) <= 22100 / (100 * 30^2).
        self.assertAlmostEqual(22100 / (100 * 900), 0.245556, places=6)

    def test_figure_coordinates_match_code(self):
        curves = {"exact": [pr.exact_mean_tail(*REVENUE, n, 100) for n in FIGURE_N],
                  "clt": [pr.clt_mean_tail(70, 22100, n, 100) for n in FIGURE_N]}
        chapter = Path(__file__).resolve().parents[2] / "book/parts/mathematics/probability"
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for name, values in curves.items():
                block = re.search(r"%% clt:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name} curve not found")
                points = [tuple(map(float, xy.split(",")))
                          for xy in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([int(n) for n, _ in points], FIGURE_N)
                for (_, got), want in zip(points, values):
                    self.assertAlmostEqual(got / want, 1, delta=0.001)


class TestEstimation(unittest.TestCase):
    def test_bernoulli_mle(self):
        self.assertAlmostEqual(pr.bernoulli_log_likelihood(0.7, 7, 10), -6.108643, places=6)
        self.assertAlmostEqual(pr.bernoulli_log_likelihood(0.5, 7, 10), -6.931472, places=6)
        best = max((i / 1000 for i in range(1, 1000)),
                   key=lambda p: pr.bernoulli_log_likelihood(p, 7, 10))
        self.assertAlmostEqual(best, 0.7)

    def test_gaussian_mle(self):
        mu, var = pr.gaussian_mle([28, 35, 31, 26, 30])
        self.assertAlmostEqual(mu, 30)
        self.assertAlmostEqual(var, 9.2)
        self.assertAlmostEqual(46 / 4, 11.5)

    def test_beta_map(self):
        self.assertEqual(pr.beta_posterior(2, 2, 7, 10), (9, 5, 8 / 12))
        self.assertAlmostEqual(8 / 12, 0.666667, places=6)
        self.assertAlmostEqual(9 / 14, 0.642857, places=6)
        self.assertEqual(pr.beta_posterior(2, 2, 0, 3), (2, 5, 0.2))


class TestMonteCarlo(unittest.TestCase):
    def test_inverse_cdf_exponential(self):
        est, se = pr.monte_carlo(lambda t: t > 60, lambda r: pr.sample_exponential(1 / 30, r), 10000)
        self.assertAlmostEqual(est, 0.1320, places=4)
        self.assertAlmostEqual(se, 0.0034, places=4)
        self.assertAlmostEqual(math.exp(-2), 0.135335, places=6)
        self.assertAlmostEqual((math.exp(-2) - est) / se, 0.99, places=2)

    def test_rare_event_relative_error(self):
        # Relative standard error sqrt((1 - p) / (n p)) for p = 0.001 and n = 10000.
        self.assertAlmostEqual(math.sqrt(0.999 / (10000 * 0.001)), 0.316070, places=6)
        self.assertAlmostEqual(10000 * 0.001, 10)

    def test_box_muller(self):
        rng = random.Random(0)
        xs = [x for _ in range(10000) for x in pr.box_muller(rng)]
        mean = sum(xs) / len(xs)
        var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
        self.assertAlmostEqual(mean, 0, delta=0.02)
        self.assertAlmostEqual(var, 1, delta=0.03)

    def test_delivery_probability(self):
        est, se = pr.monte_carlo(lambda t: t > 40, lambda r: 30 + 5 * pr.box_muller(r)[0], 10000)
        self.assertAlmostEqual(est, 0.0252, places=4)
        self.assertAlmostEqual(se, 0.00157, places=5)
        exact = 1 - pr.Z.cdf(2)
        self.assertLess(abs(est - exact), 2 * se)
        self.assertAlmostEqual((est - exact) / se, 1.56, places=2)


class TestAgainstScipy(unittest.TestCase):
    def test_distributions(self):
        try:
            from scipy import stats
        except ImportError:
            self.skipTest("scipy not installed; run `make venv`")
        self.assertAlmostEqual(stats.poisson.sf(5, 3), pr.poisson_tail(6, 3), places=12)
        self.assertAlmostEqual(stats.binom.pmf(0, 1000, 0.003), pr.binomial_pmf(0, 1000, 0.003),
                               places=12)
        self.assertAlmostEqual(stats.norm.sf(40, 30, 5), 1 - pr.Z.cdf(2), places=12)
        # Exact tail of the mean by brute-force convolution of the three-point distribution.
        pmf = {0: 1.0}
        for _ in range(30):
            nxt = {}
            for s, p in pmf.items():
                for v, q in zip(*REVENUE):
                    nxt[s + v] = nxt.get(s + v, 0) + p * q
            pmf = nxt
        conv = sum(p for s, p in pmf.items() if s > 100 * 30)
        self.assertAlmostEqual(conv, pr.exact_mean_tail(*REVENUE, 30, 100), places=12)
        self.assertAlmostEqual(stats.beta(9, 5).mean(), 9 / 14, places=12)
