"""Reproduce every number printed in the chapter "The theoretical framework of machine learning"."""
import math
import random
import unittest

from aiguide import learning_theory as lt

H = lambda x: 1 if x >= 1 else 0        # noqa: E731  the Bayes classifier of the discrete example
H2 = lambda x: 1 if x >= 2 else 0       # noqa: E731  a worse rule


class TestRiskAndERM(unittest.TestCase):
    def test_true_and_bayes_risk(self):
        self.assertAlmostEqual(lt.true_risk(H), 0.19)
        self.assertAlmostEqual(0.5 * 0.1 + 0.3 * 0.4 + 0.2 * 0.1, 0.19)
        self.assertAlmostEqual(lt.true_risk(H2), 0.25)
        self.assertAlmostEqual(0.5 * 0.1 + 0.3 * 0.6 + 0.2 * 0.1, 0.25)
        self.assertAlmostEqual(lt.bayes_risk(), 0.19)

    def test_one_sample_fools_erm(self):
        data = lt.sample(10, random.Random(1))
        self.assertEqual(sum(1 for x, _ in data if x == 1), 3)
        self.assertEqual([y for x, y in data if x == 1], [0, 1, 0])
        self.assertAlmostEqual(lt.empirical_risk(H, data), 0.4)
        self.assertAlmostEqual(lt.empirical_risk(H2, data), 0.3)

    def test_probability_erm_picks_the_worse_rule(self):
        self.assertAlmostEqual(lt.p_erm_wrong(10), 0.367709, places=6)
        self.assertAlmostEqual(lt.p_erm_wrong(100), 0.135794, places=6)
        self.assertAlmostEqual(lt.p_erm_wrong(1000), 0.000245, places=6)
        rng, wrong = random.Random(0), 0.0
        for _ in range(20000):
            d = lt.sample(10, rng)
            a, b = lt.empirical_risk(H, d), lt.empirical_risk(H2, d)
            wrong += 1 if b < a else 0.5 if a == b else 0
        self.assertAlmostEqual(wrong / 20000, 0.362375, places=6)

    def test_standard_error_of_empirical_risk(self):
        self.assertAlmostEqual(math.sqrt(0.19 * 0.81 / 10), 0.124056, places=6)


class TestOverfitting(unittest.TestCase):
    def test_memorizer_versus_threshold(self):
        data = lt.step_sample(50, 0)
        t, train_err = lt.erm_threshold(data)
        self.assertAlmostEqual(t, 0.499132, places=6)
        self.assertAlmostEqual(train_err, 0.1)
        self.assertAlmostEqual(lt.threshold_risk(t), 0.100694, places=6)
        self.assertAlmostEqual(lt.threshold_risk(0.5), 0.1)
        self.assertAlmostEqual(lt.empirical_risk(lt.memorizer(data), data), 0.0)
        # The memorizer predicts 0 on every new x, so its risk is P(y = 1) = 0.5.
        self.assertAlmostEqual(0.5 * 0.1 + 0.5 * 0.9, 0.5)


class TestBiasVariance(unittest.TestCase):
    TABLE = {0: (0.4667, 0.0062, 0.5629, 0.5498), 1: (0.2427, 0.0120, 0.3447, 0.3210),
             3: (0.0064, 0.0236, 0.1200, 0.0733), 5: (0.0000, 0.0361, 0.1261, 0.0542),
             9: (0.0000, 0.0601, 0.1501, 0.0301), 14: (0.0001, 0.0902, 0.1802, 0.0000)}

    def test_table(self):
        for deg, (b2, var, test, train) in self.TABLE.items():
            r = lt.bias_variance(deg)
            self.assertAlmostEqual(r["bias2"], b2, places=4, msg=deg)
            self.assertAlmostEqual(r["variance"], var, places=4, msg=deg)
            self.assertAlmostEqual(r["test_mse"], test, places=4, msg=deg)
            self.assertAlmostEqual(r["train_mse"], train, places=4, msg=deg)

    CURVE = [(0.5498, 0.5629), (0.3210, 0.3447), (0.3149, 0.3508), (0.0733, 0.1200),
             (0.0674, 0.1259), (0.0542, 0.1261), (0.0484, 0.1318), (0.0420, 0.1382),
             (0.0361, 0.1441), (0.0301, 0.1501), (0.0246, 0.1557), (0.0180, 0.1623),
             (0.0118, 0.1684), (0.0059, 0.1744), (0.0000, 0.1802)]

    def test_curve_in_figure(self):
        for deg, (train, test) in enumerate(self.CURVE):
            r = lt.bias_variance(deg)
            self.assertAlmostEqual(r["train_mse"], train, places=4, msg=deg)
            self.assertAlmostEqual(r["test_mse"], test, places=4, msg=deg)

    def test_variance_matches_sigma2_p_over_n(self):
        for deg in (3, 9, 14):
            self.assertAlmostEqual(lt.bias_variance(deg)["variance"], 0.09 * (deg + 1) / 15, delta=0.002)
        self.assertAlmostEqual(0.09 * 4 / 15, 0.024)
        self.assertAlmostEqual(0.09 * (1 - 10 / 15), 0.03)


class TestPACAndVC(unittest.TestCase):
    def test_finite_class_sample_size(self):
        self.assertEqual(lt.finite_class_samples(100, 0.05, 0.05), 1659)
        self.assertAlmostEqual(math.log(4000), 8.294050, places=6)
        self.assertAlmostEqual(8.294050 / 0.005, 1658.81, places=2)

    def test_shattering(self):
        grid = [i / 10 for i in range(-10, 21)]
        self.assertTrue(lt.shatters(lt.thresholds(grid), [0.3]))
        self.assertFalse(lt.shatters(lt.thresholds(grid), [0.3, 0.7]))
        self.assertTrue(lt.shatters(lt.intervals(grid), [0.3, 0.7]))
        self.assertFalse(lt.shatters(lt.intervals(grid), [0.2, 0.5, 0.8]))

    def test_no_free_lunch(self):
        self.assertAlmostEqual(lt.nfl_off_training_accuracy(lt.majority_learner), 0.5)
        self.assertAlmostEqual(lt.nfl_off_training_accuracy(lt.nearest_learner), 0.5)


class TestLeakage(unittest.TestCase):
    def test_feature_selection_outside_cv(self):
        self.assertEqual(lt.selection_leakage(), {"wrong": 0.94, "right": 0.48})

    def test_rows_of_one_customer_in_both_splits(self):
        self.assertEqual(lt.group_leakage(), {"random": 1.0, "group": 0.56})


class TestAgainstNumpy(unittest.TestCase):
    def test_poly_fit_matches_numpy(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed; run `make venv`")
        rng = random.Random(3)
        xs = [-1 + 2 * i / 14 for i in range(15)]
        ys = [lt.f_true(x) + rng.gauss(0, 0.3) for x in xs]
        for deg in (1, 3, 9):
            ref = np.polynomial.polynomial.polyfit(xs, ys, deg)
            for a, b in zip(lt.poly_fit(xs, ys, deg), ref):
                self.assertAlmostEqual(a, float(b), places=6)


if __name__ == "__main__":
    unittest.main()
