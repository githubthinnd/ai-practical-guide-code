"""Reproduce every number printed in the chapter "Model evaluation, selection and calibration"."""
import math
import unittest

from aiguide import evaluation as ev
from aiguide.memo import memo_module
ev = memo_module(ev)   # expensive experiments cached on disk, see aiguide/memo.py

# Regression example: five predictions.
Y_REG = [10.0, 12.0, 8.0, 15.0, 5.0]
P_REG = [11.0, 12.0, 6.0, 13.0, 9.0]
# Classification example: ten customers, churn label and model score.
SCORES = [0.95, 0.85, 0.80, 0.70, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10]
LABELS = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
# Ranking example: graded relevance of the five results of one query.
REL = [3, 2, 0, 1, 0]
GRID = list(range(1, 31, 2))


class TestRegressionMetrics(unittest.TestCase):
    def test_worked_example(self):
        m = ev.regression_metrics(Y_REG, P_REG)
        self.assertAlmostEqual(m["mae"], 1.8, places=12)          # 9 / 5
        self.assertAlmostEqual(m["mse"], 5.0, places=12)          # 25 / 5
        self.assertAlmostEqual(m["rmse"], 2.236068, places=6)
        self.assertAlmostEqual(m["mape"], 0.256667, places=6)
        self.assertAlmostEqual(m["r2"], 0.568966, places=6)       # 1 - 25 / 58

    def test_printed_intermediates(self):
        self.assertAlmostEqual(1 / 10 + 0 + 2 / 8 + 2 / 15 + 4 / 5, 1.283333, places=6)
        self.assertAlmostEqual(2 / 15, 0.133333, places=6)
        self.assertAlmostEqual(1.283333 / 5, 0.256667, places=6)
        self.assertAlmostEqual(math.sqrt(5), 2.236068, places=6)
        self.assertAlmostEqual(25 / 58, 0.431034, places=6)

    def test_mape_asymmetry(self):
        # Same absolute error 5, different direction relative to the truth.
        # (The second point is predicted exactly; it only keeps R^2 defined.)
        self.assertAlmostEqual(ev.regression_metrics([10.0, 20.0], [15.0, 20.0])["mape"], 0.5 / 2)
        self.assertAlmostEqual(ev.regression_metrics([15.0, 20.0], [10.0, 20.0])["mape"], (1 / 3) / 2)


class TestClassificationMetrics(unittest.TestCase):
    def test_confusion_at_half(self):
        c = ev.confusion(LABELS, SCORES, 0.5)
        self.assertEqual(c, {"tp": 3, "fp": 2, "fn": 1, "tn": 4})
        p, r, f1 = ev.precision_recall_f1(c)
        self.assertAlmostEqual(p, 0.6)
        self.assertAlmostEqual(r, 0.75)
        self.assertAlmostEqual(f1, 0.666667, places=6)
        self.assertAlmostEqual(0.9 / 1.35, 0.666667, places=6)

    def test_roc_auc_by_pair_counting(self):
        self.assertAlmostEqual(ev.roc_auc(LABELS, SCORES), 20 / 24)
        self.assertAlmostEqual(20 / 24, 0.833333, places=6)
        self.assertEqual(ev.roc_points(LABELS, SCORES), [
            (0.0, 0.0), (0.0, 0.25), (0.0, 0.5), (1 / 6, 0.5), (1 / 6, 0.75), (1 / 3, 0.75),
            (0.5, 0.75), (0.5, 1.0), (2 / 3, 1.0), (5 / 6, 1.0), (1.0, 1.0)])

    def test_pr_points(self):
        want = [(0.25, 1), (0.5, 1), (0.5, 2 / 3), (0.75, 0.75), (0.75, 0.6), (0.75, 0.5),
                (1, 4 / 7), (1, 0.5), (1, 4 / 9), (1, 0.4)]
        for (r, p), (wr, wp) in zip(ev.pr_points(LABELS, SCORES), want):
            self.assertAlmostEqual(r, wr)
            self.assertAlmostEqual(p, wp)

    def test_average_precision(self):
        self.assertAlmostEqual(ev.average_precision(LABELS, SCORES), 0.830357, places=6)
        self.assertAlmostEqual((1 + 1 + 0.75 + 0.571429) / 4, 0.830357, places=6)
        self.assertAlmostEqual(4 / 7, 0.571429, places=6)

    def test_prevalence_changes_ap_not_auc(self):
        pos = [s for s, y in zip(SCORES, LABELS) if y]
        neg = [s for s, y in zip(SCORES, LABELS) if not y]
        s2, y2 = pos + neg * 20, [1] * 4 + [0] * 120
        self.assertAlmostEqual(ev.roc_auc(y2, s2), 0.833333, places=6)
        self.assertAlmostEqual(ev.average_precision(y2, s2), 0.548234, places=6)
        self.assertAlmostEqual((1 + 1 + 3 / 23 + 4 / 64) / 4, 0.548234, places=6)
        self.assertAlmostEqual(3 / 23, 0.130435, places=6)
        c = ev.confusion(y2, s2, 0.5)
        self.assertEqual((c["tp"], c["fp"]), (3, 40))
        self.assertAlmostEqual(ev.precision_recall_f1(c)[0], 0.069767, places=6)


class TestThresholdAndCost(unittest.TestCase):
    def test_cost_table(self):
        rows = {round(t, 2): (fp, fn, cost) for t, fp, fn, cost in ev.expected_costs(LABELS, SCORES, 100, 500)}
        self.assertEqual(rows[0.6], (2, 1, 700))        # threshold 0.5 behaves like 0.6
        self.assertEqual(rows[0.4], (3, 0, 300))        # the minimum
        self.assertEqual(rows[0.95], (0, 3, 1500))
        self.assertEqual(rows[0.2], (5, 0, 500))        # threshold just below t* = 1/6 territory
        self.assertEqual(min(c for _, _, c in rows.values()), 300)

    def test_bayes_threshold(self):
        self.assertAlmostEqual(ev.bayes_threshold(100, 500), 0.166667, places=6)

    def test_prior_shift_correction(self):
        self.assertAlmostEqual(ev.prior_shift(0.8, 0.5, 0.02), 0.075472, places=6)
        self.assertAlmostEqual(4 * 0.02 / 0.98, 0.081633, places=6)
        self.assertAlmostEqual(0.081633 / 1.081633, 0.075472, places=6)


class TestRankingMetrics(unittest.TestCase):
    def test_ndcg(self):
        self.assertAlmostEqual(ev.dcg(REL), 4.692536, places=6)
        self.assertAlmostEqual(ev.dcg(sorted(REL, reverse=True)), 4.761860, places=6)
        self.assertAlmostEqual(ev.ndcg(REL), 0.985442, places=6)
        self.assertAlmostEqual(2 / math.log2(3), 1.261860, places=6)
        self.assertAlmostEqual(1 / math.log2(5), 0.430677, places=6)
        self.assertAlmostEqual(4.692536 / 4.761860, 0.985442, places=6)

    def test_precision_at_k_and_mrr(self):
        self.assertAlmostEqual(ev.precision_at_k(REL, 3), 2 / 3)
        self.assertAlmostEqual(ev.mrr([[1, 0, 0], [0, 0, 1], [0, 1, 0]]), 0.611111, places=6)


class TestModelSelection(unittest.TestCase):
    def test_selection_bias_on_noise_seed0(self):
        X, y = ev.noise_data(100, 10, 0)
        k, best = ev.select_k(X, y, list(range(100)), GRID)
        self.assertEqual((k, best), (13, 0.62))
        self.assertAlmostEqual(ev.nested_cv(X, y, GRID), 0.53)
        Xt, yt = ev.noise_data(2000, 10, 100)
        acc = sum(p == q for p, q in zip(ev.knn_predict(X, y, Xt, k), yt)) / 2000
        self.assertAlmostEqual(acc, 0.525)

    def test_selection_bias_over_50_replications(self):
        best, nested = [], []
        for seed in range(50):
            X, y = ev.noise_data(100, 10, seed)
            best.append(ev.select_k(X, y, list(range(100)), GRID)[1])
            nested.append(ev.nested_cv(X, y, GRID))
        self.assertAlmostEqual(sum(best) / 50, 0.5626, places=4)
        self.assertAlmostEqual(sum(nested) / 50, 0.5046, places=4)
        self.assertEqual(sum(b > 0.55 for b in best), 30)
        self.assertEqual(sum(n > 0.55 for n in nested), 7)


class TestCalibration(unittest.TestCase):
    def test_ece_and_brier_by_hand(self):
        self.assertAlmostEqual(ev.ece(LABELS, SCORES, n_bins=2), 0.135, places=12)
        self.assertAlmostEqual(0.5 * 0.18 + 0.5 * 0.09, 0.135, places=12)
        self.assertAlmostEqual(ev.brier(LABELS, SCORES), 0.18175, places=12)

    def test_pav_by_hand(self):
        ys = [float(y) for _, y in sorted(zip(SCORES, LABELS))]
        self.assertEqual(ys, [0, 0, 0, 1, 0, 0, 1, 0, 1, 1])
        fit = ev.pav(ys)
        for got, want in zip(fit, [0, 0, 0, 1 / 3, 1 / 3, 1 / 3, 0.5, 0.5, 1, 1]):
            self.assertAlmostEqual(got, want)

    def test_recalibrating_an_overconfident_model(self):
        pc, yc = ev.overconfident_data(2000, 1)
        pt, yt = ev.overconfident_data(10000, 2)
        a, b = ev.platt_fit([ev.logit(p) for p in pc], yc)
        self.assertAlmostEqual(a, 0.3371, places=4)          # truth: 1/3
        self.assertAlmostEqual(b, -0.0142, places=4)         # truth: 0
        platt = [ev.sigmoid(a * ev.logit(p) + b) for p in pt]
        iso = ev.isotonic_fit(pc, yc)
        iso_p = [iso(p) for p in pt]
        truth = [ev.sigmoid(ev.logit(p) / 3) for p in pt]
        for q, e, br in [(pt, 0.1516, 0.2063), (platt, 0.0098, 0.1791),
                         (iso_p, 0.0213, 0.1798), (truth, 0.0088, 0.1791)]:
            self.assertAlmostEqual(ev.ece(yt, q), e, places=4)
            self.assertAlmostEqual(ev.brier(yt, q), br, places=4)
        # A monotone recalibration does not change the ranking.
        self.assertAlmostEqual(ev.roc_auc(yt[:2000], platt[:2000]), ev.roc_auc(yt[:2000], pt[:2000]))


class TestModelComparison(unittest.TestCase):
    def test_mcnemar(self):
        stat, p = ev.mcnemar(25, 10)
        self.assertAlmostEqual(stat, 5.6, places=12)                 # 14^2 / 35
        self.assertAlmostEqual(p, 0.017960, places=6)
        self.assertAlmostEqual(ev.mcnemar_exact(25, 10), 0.016674, places=6)

    def test_paired_bootstrap(self):
        lo, hi = ev.paired_bootstrap_diff(25, 10, 500)
        self.assertEqual((lo, hi), (0.008, 0.052))
        se = math.sqrt((35 / 500 - (15 / 500) ** 2) / 500)
        self.assertAlmostEqual(se, 0.011756, places=6)
        self.assertAlmostEqual(1.96 * 0.011756, 0.023042, places=6)

    def test_slice_recall(self):
        self.assertAlmostEqual(45 / 50, 0.9)
        self.assertAlmostEqual(15 / 30, 0.5)
        self.assertAlmostEqual((45 + 15) / (50 + 30), 0.75)


class TestAgainstLibraries(unittest.TestCase):
    """Independent check with scikit-learn and SciPy (skipped without `make venv`)."""

    def setUp(self):
        try:
            import sklearn.metrics  # noqa: F401
            import scipy.stats  # noqa: F401
        except ImportError:
            self.skipTest("numpy/scikit-learn/scipy not installed; run `make venv`")

    def test_metrics_match(self):
        import numpy as np
        from scipy.stats import chi2
        from sklearn import metrics as M
        from sklearn.isotonic import IsotonicRegression
        self.assertAlmostEqual(M.mean_absolute_error(Y_REG, P_REG), 1.8)
        self.assertAlmostEqual(M.mean_absolute_percentage_error(Y_REG, P_REG), 0.2566666666, places=8)
        self.assertAlmostEqual(M.r2_score(Y_REG, P_REG), 0.5689655172, places=8)
        self.assertAlmostEqual(M.roc_auc_score(LABELS, SCORES), ev.roc_auc(LABELS, SCORES))
        self.assertAlmostEqual(M.average_precision_score(LABELS, SCORES), ev.average_precision(LABELS, SCORES))
        self.assertAlmostEqual(M.brier_score_loss(LABELS, SCORES), ev.brier(LABELS, SCORES))
        self.assertAlmostEqual(M.ndcg_score(np.array([REL]), np.array([[5, 4, 3, 2, 1]])), ev.ndcg(REL))
        order = sorted(range(10), key=lambda i: SCORES[i])
        iso = IsotonicRegression().fit([SCORES[i] for i in order], [LABELS[i] for i in order])
        for got, want in zip(iso.predict([SCORES[i] for i in order]), ev.pav([float(LABELS[i]) for i in order])):
            self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(chi2.sf(5.6, 1), ev.mcnemar(25, 10)[1])


if __name__ == "__main__":
    unittest.main()
