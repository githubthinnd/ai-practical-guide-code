"""Appendix E, part Machine Learning: every number printed in the worked answers to the [C] exercises is recomputed
with the chapters' own functions (or aiguide.solutions_machine_learning) and must appear, with the same rounding,
in both language versions of the fragment."""
import math
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/solutions/machine-learning/vi.tex",
           "book/appendices/solutions/machine-learning/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}

from aiguide import solutions_machine_learning as S
from aiguide import learning_theory as LT, linear_models as LM, evaluation as EV, features as FE, trees as TR

try:
    import numpy as np
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import kernels as KN, probmodels as PM, unsupervised as US, timeseries as TS
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


class Printed(unittest.TestCase):
    def num(self, value: float, printed: str):
        """value rounds to the printed decimal string, and \\num{printed} is in vi.tex and en.tex."""
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        self.assertLessEqual(abs(value - float(printed)), 0.5 * 10 ** -decimals + 1e-12, msg=printed)
        for path, text in TEXTS.items():
            self.assertIn(r"\num{%s}" % printed, text, msg=f"{printed} missing in {path}")


class TestLearningFramework(Printed):
    def test_c1_risks(self):
        eta = {**LT.ETA, 1: 0.4}
        self.num(LT.true_risk(lambda x: int(x >= 1), eta=eta), "0.25")
        self.num(LT.true_risk(lambda x: int(x >= 2), eta=eta), "0.19")
        self.num(LT.bayes_risk(eta=eta), "0.19")
        bayes = [int(eta[x] > 0.5) for x in (0, 1, 2)]
        self.assertEqual(bayes, [0, 0, 1])                    # = h'(x) = 1{x >= 2}
        for p, terms in ((0.5 * 0.1, "0.05"), (0.3 * 0.6, "0.18"), (0.2 * 0.1, "0.02"), (0.3 * 0.4, "0.12")):
            self.num(p, terms)

    def test_c2_sample_size(self):
        self.num(math.log(2 * 1000 / 0.01), "12.206073")
        self.num(math.log(2 * 1000 / 0.01) / (2 * 0.02 ** 2), "15257.59")
        self.assertEqual(LT.finite_class_samples(1000, 0.02, 0.01), 15258)
        eps = S.finite_class_epsilon(1000, 0.01, 5000)
        self.num(eps, "0.034937")
        self.num(2 * eps, "0.0699")


class TestLinearModels(Printed):
    def test_c1_normal_equations(self):
        x, y = [0.0, 1.0, 2.0], [1.0, 3.0, 4.0]
        b, w = LM.ols([[v] for v in x], y)
        self.assertAlmostEqual(b, 7 / 6)
        self.assertAlmostEqual(w, 1.5)
        self.num(b, "1.166667")
        Xb = LM.add_bias([[v] for v in x])
        self.assertEqual(LM.gram(Xb), [[3.0, 3.0], [3.0, 5.0]])
        self.assertEqual(LM.at_vec(Xb, y), [8.0, 11.0])
        r = S.residuals(x, y, [b, w])
        for got, want in zip(r, (-1 / 6, 1 / 3, -1 / 6)):
            self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(sum(r), 0.0)
        self.assertAlmostEqual(sum(xi * ri for xi, ri in zip(x, r)), 0.0)

    def test_c2_logistic_gradient(self):
        g = LM.logistic_grad([[1.0], [2.0]], [1, 0], [0.0, 0.0])
        self.assertAlmostEqual(g[0], 0.0)
        self.num(g[1], "0.25")


class TestModelEvaluation(Printed):
    Y = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
    S = [0.95, 0.85, 0.80, 0.70, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10]

    def test_c1_constant_predictions(self):
        y = [2.0, 4.0, 4.0, 10.0]
        mean = EV.regression_metrics(y, [5.0] * 4)
        med = EV.regression_metrics(y, [4.0] * 4)
        self.num(mean["mae"], "2.5")
        self.assertAlmostEqual(mean["rmse"], 3.0)
        self.num(mean["mape"], "0.625")
        self.assertAlmostEqual(med["mae"], 2.0)
        self.num(med["rmse"], "3.162278")
        self.num(med["mape"], "0.4")
        # The mean minimizes MSE, the median MAE (over a fine grid of constants).
        grid = [i / 100 for i in range(0, 1201)]
        self.assertAlmostEqual(min(grid, key=lambda c: sum((t - c) ** 2 for t in y)), 5.0)
        self.assertAlmostEqual(min(grid, key=lambda c: sum(abs(t - c) for t in y)), 4.0)

    def test_c2_confusion_and_auc(self):
        c = EV.confusion(self.Y, self.S, 0.65)
        self.assertEqual(c, {"tp": 3, "fp": 1, "fn": 1, "tn": 5})
        for v in EV.precision_recall_f1(c):
            self.num(v, "0.75")
        self.num(EV.roc_auc(self.Y, self.S), "0.833333")
        s2 = list(self.S)
        s2[6] = 0.75
        self.assertAlmostEqual(EV.roc_auc(self.Y, s2), 22 / 24)
        self.num(EV.roc_auc(self.Y, s2), "0.916667")


class TestFeatureEngineering(Printed):
    def test_c1_target_encoding(self):
        # The store (8 customers, 3 churned) inside data whose overall churn rate is exactly 0.2.
        cats = ["store"] * 8 + ["other"] * 32
        labels = [1] * 3 + [0] * 5 + [1] * 5 + [0] * 27
        self.assertAlmostEqual(sum(labels) / len(labels), 0.2)
        for m, printed in ((0, "0.375"), (10, "0.277778"), (100, "0.212963")):
            self.num(FE.target_encode(cats, labels, m)["store"], printed)
        self.num(8 / 18, "0.444444")
        self.num(8 / 108, "0.074074")

    def test_c2_cyclical(self):
        e = {t: FE.cyclical(t, 12) for t in (1, 6, 12)}
        self.num(e[1][0], "0.5")
        self.num(e[1][1], "0.866025")
        self.assertAlmostEqual(e[6][0], 0.0)
        self.assertAlmostEqual(e[6][1], -1.0)
        self.assertAlmostEqual(e[12][0], 0.0)
        self.assertAlmostEqual(e[12][1], 1.0)
        d1, d2 = math.dist(e[12], e[1]), math.dist(e[1], e[6])
        self.num(d1 ** 2, "0.267949")
        self.num(d2 ** 2, "3.732051")
        self.num(d1, "0.517638")
        self.num(d2, "1.931852")
        self.assertAlmostEqual(d1, 2 * math.sin(math.pi / 12))
        self.assertAlmostEqual(d2, 2 * math.sin(5 * math.pi / 12))


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestKernelInstance(Printed):
    def test_c1_distances(self):
        q, A, B, sd = map(np.array, ([25.0, 10.0], [27.0, 40.0], [40.0, 12.0], [10.0, 40.0]))
        dA, dB = A - q, B - q
        self.num(float(np.linalg.norm(dA)), "30.0666")
        self.num(float(np.linalg.norm(dB)), "15.1327")
        self.assertEqual((np.abs(dA).sum(), np.abs(dB).sum()), (32.0, 17.0))
        self.num(float((dA / sd) @ (dA / sd)), "0.6025")
        self.num(float((dB / sd) @ (dB / sd)), "2.2525")
        self.num(float(np.linalg.norm(dA / sd)), "0.7762")
        self.num(float(np.linalg.norm(dB / sd)), "1.5008")
        self.num(float(np.abs(dA / sd).sum()), "0.95")
        self.num(float(np.abs(dB / sd).sum()), "1.55")

    def test_c2_new_support_vectors(self):
        from sklearn.svm import SVC
        X = np.vstack([KN.HARD_X, [[2.0, 0.0]]])
        y = np.r_[KN.HARD_Y, 1]
        m = SVC(kernel="linear", C=1e8).fit(X, y)
        np.testing.assert_allclose(m.coef_[0], [2.0, 0.0], atol=1e-3)
        self.assertAlmostEqual(float(m.intercept_[0]), -3.0, delta=1e-3)
        self.assertEqual(sorted(m.support_.tolist()), [0, 6])
        np.testing.assert_allclose(np.abs(m.dual_coef_[0]), [2.0, 2.0], atol=1e-3)
        w, b = np.array([2.0, 0.0]), -3.0
        np.testing.assert_allclose(y * (X @ w + b), [1, 3, 3, 3, 3, 5, 1])
        self.assertAlmostEqual(2 / np.linalg.norm(w), 1.0)

    def test_c3_kernels(self):
        x, z = np.array([2.0, -1.0]), np.array([1.0, 3.0])
        self.assertAlmostEqual(float(KN.poly_kernel(x[None], z[None])[0, 0]), 0.0)
        np.testing.assert_allclose(KN.phi_poly2(x) * KN.phi_poly2(z), [1, 4, -6, 4, 9, -12])
        self.num(float(KN.rbf_kernel(x[None], z[None], 0.1)[0, 0]), "0.182684")


class TestTreesEnsembles(Printed):
    def test_c1_gain(self):
        self.num(TR.entropy([8, 12]), "0.970951")
        self.num(TR.entropy([6, 2]), "0.811278")
        self.num(TR.entropy([2, 10]), "0.650022")
        self.num(TR.information_gain([8, 12], [[6, 2], [2, 10]]), "0.256426")
        self.num(TR.gini([8, 12]), "0.48")
        self.num(TR.gini([6, 2]), "0.375")
        self.num(TR.gini([2, 10]), "0.277778")
        self.num(TR.information_gain([8, 12], [[6, 2], [2, 10]], TR.gini), "0.163333")

    def test_c2_adaboost(self):
        eps, alpha, w = TR.adaboost_round([1 / 8] * 8, [False, False] + [True] * 6)
        self.num(eps, "0.25")
        self.num(alpha, "0.549306")
        self.num(math.exp(alpha), "1.732051")
        self.num(math.exp(-alpha), "0.577350")
        self.num(2 * math.sqrt(eps * (1 - eps)), "0.866025")
        self.num(w[0], "0.25")
        self.num(w[-1], "0.083333")
        self.assertAlmostEqual(w[-1], 1 / 12)
        self.assertAlmostEqual(sum(w[:2]), 0.5)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestProbabilisticModels(Printed):
    def test_c1_naive_bayes(self):
        X = np.array(PM.HAM_DOCS + PM.SPAM_DOCS)
        y = np.array([0, 0, 0, 1, 1, 1])
        q = np.array([[1, 0, 0, 0, 1]])                       # "miễn phí báo cáo"
        want = {1.0: ("0.027778", "0.010204", "0.268657"), 0.5: ("0.029086", "0.006616", "0.185318")}
        for alpha, (ham, spam, post) in want.items():
            lp, ll = PM.nb_fit(X, y, alpha)
            joint = np.exp(q @ ll.T + lp)[0]
            self.num(float(joint[0]), ham)
            self.num(float(joint[1]), spam)
            self.num(float(PM.nb_posterior(q, lp, ll)[0, 1]), post)

    def test_c2_responsibilities(self):
        r, _ = PM.e_step(np.array([[1.0], [2.0]]), np.array([0.7, 0.3]), np.array([[0.0], [3.0]]),
                         np.array([[[1.0]], [[4.0]]]))
        self.assertAlmostEqual(float(r[0, 0]), 14 / 17)
        self.num(float(r[0, 0]), "0.823529")
        self.num(float(r[1, 0]), "0.417133")
        for x, d1, j1, d2, j2 in ((1, "0.241971", "0.169380", "0.120985", "0.036296"),
                                  (2, "0.053991", "0.037794", "0.176033", "0.052810")):
            self.num(S.normal_pdf(x, 0, 1), d1)
            self.num(0.7 * S.normal_pdf(x, 0, 1), j1)
            self.num(S.normal_pdf(x, 3, 4), d2)
            self.num(0.3 * S.normal_pdf(x, 3, 4), j2)

    def test_c3_parameter_count(self):
        from sklearn.mixture import GaussianMixture
        self.assertEqual(S.gmm_free_params(1, 2), 5)
        self.assertEqual(S.gmm_free_params(4, 2) - S.gmm_free_params(3, 2), 6)
        self.assertEqual(S.gmm_free_params(3, 2), 17)
        X = np.random.default_rng(0).normal(size=(50, 2))
        for k in (1, 2, 3):
            for d in (2,):
                self.assertEqual(GaussianMixture(k, init_params="random", random_state=0).fit(X)._n_parameters(), S.gmm_free_params(k, d))
        self.num(6 * math.log(1000), "41.45")


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestUnsupervised(Printed):
    def test_c1_lloyd(self):
        steps = US.lloyd_example(x=(0.0, 1.0, 3.0, 10.0, 12.0), c=(0.0, 3.0))
        self.assertEqual(len(steps), 3)
        self.assertEqual([s[0] for s in steps], [[0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 1, 1]])
        self.num(steps[0][1][1], "8.333333")
        self.num(steps[0][2], "45.166667")
        self.num(steps[1][1][0], "1.333333")
        self.assertAlmostEqual(steps[1][1][1], 11.0)
        self.num(steps[1][2], "6.666667")
        self.assertEqual(steps[2], steps[1])
        self.num(sum(steps[0][1]) / 2, "4.416667")
        self.num(sum(steps[1][1]) / 2, "6.166667")

    def test_c2_silhouette_and_linkage(self):
        from scipy.cluster.hierarchy import linkage
        a, b, s = S.silhouette_point(3.0, [0.0, 1.0, 3.0], [7.0, 8.5])
        self.num(a, "2.5")
        self.num(b, "4.75")
        self.num(s, "0.473684")
        x = np.array([[0.0], [1.0], [3.0], [7.0], [8.5]])
        heights = {m: linkage(x, method=m)[:, 2].tolist() for m in ("single", "average", "complete")}
        np.testing.assert_allclose(heights["single"], [1, 1.5, 2, 4])
        np.testing.assert_allclose(heights["complete"], [1, 1.5, 3, 8.5])
        np.testing.assert_allclose(heights["average"][:3], [1, 1.5, 2.5])
        self.num(heights["average"][3], "6.416667")
        merges = {m: linkage(x, method=m)[:, :2].tolist() for m in heights}
        self.assertEqual(merges["single"], merges["average"])
        self.assertEqual(merges["complete"], merges["average"])

    def test_c3_mahalanobis(self):
        cov = np.array([[4.0, 2.0], [2.0, 3.0]])
        d2 = US.mahalanobis_scores(np.array([[4.0, 0.0], [0.0, 4.0]]), np.zeros(2), cov)
        np.testing.assert_allclose(d2, [6.0, 8.0])
        np.testing.assert_allclose(1 / np.diag(np.linalg.inv(cov)), [8 / 3, 2])
        self.num(US.chi2_threshold(2, 0.99), "9.210")


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestTimeSeries(Printed):
    def test_c1_ses(self):
        yhat, level = TS.ses(np.array([10.0, 14.0, 12.0, 16.0]), 0.2, level0=10.0)
        np.testing.assert_allclose(yhat, [10, 10, 10.8, 11.04])
        self.num(float(yhat[2]), "10.8")
        self.num(float(yhat[3]), "11.04")
        self.num(float(level), "12.032")

    def test_c2_ar1_variance(self):
        self.assertAlmostEqual(S.ar1_forecast_variance(0.5, 2, 1), 4.0)
        self.assertAlmostEqual(S.ar1_forecast_variance(0.5, 2, 2), 5.0)
        self.num(S.ar1_forecast_variance(0.5, 2, math.inf), "5.333333")
        self.num(S.ar1_forecast_variance(0.5, 2, 10), "5.333328")
        self.assertAlmostEqual(S.ar1_forecast_variance(1, 2, 2), 8.0)
        self.assertAlmostEqual(S.ar1_forecast_variance(1, 2, 10), 40.0)
        self.num(40 / S.ar1_forecast_variance(0.5, 2, math.inf), "7.5")

    def test_c3_metrics(self):
        y, yhat, train = np.array([0.0, 4.0, 6.0]), np.array([1.0, 3.0, 6.0]), np.array([2.0, 3.0, 1.0, 4.0])
        self.num(float(np.mean(np.abs(y - yhat))), "0.666667")
        self.num(TS.wape(y, yhat), "0.2")
        self.num(float(TS.mase(y, yhat, train, m=1)), "0.333333")
        self.assertEqual(float(y.min()), 0.0)                  # MAPE divides by 0 on day 1


# ================================================================ [N] exercises
@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNLearningFramework(Printed):
    def test_n1_average_variance(self):
        rng = np.random.default_rng(0)
        for n, p in ((15, 4), (40, 7)):
            X = rng.normal(size=(n, p))
            H = X @ np.linalg.inv(X.T @ X) @ X.T
            np.testing.assert_allclose(H @ H, H, atol=1e-10)
            self.assertAlmostEqual(float(np.trace(H)), p)
            self.assertAlmostEqual(float(np.mean(np.diag(H))), p / n)
        xs = np.linspace(-1, 1, 15)
        X = np.vander(xs, 4)                                   # degree 3, p = 4
        H = X @ np.linalg.inv(X.T @ X) @ X.T
        self.num(0.09 * float(np.mean(np.diag(H))), "0.024")
        self.num(0.09, "0.09")
        self.num(LT.bias_variance(3)["variance"], "0.0236")

    def test_n2_vc_dimension_of_half_planes(self):
        from scipy.optimize import linprog

        def separable(pts, labels):
            # feasible (w, b) with t_i (w.x_i + b) >= 1, t_i = +-1
            t = np.where(np.array(labels) == 1, 1.0, -1.0)
            A = -t[:, None] * np.hstack([pts, np.ones((len(pts), 1))])
            res = linprog(np.zeros(3), A_ub=A, b_ub=-np.ones(len(pts)), bounds=[(None, None)] * 3)
            return res.status == 0

        rng = np.random.default_rng(1)
        for _ in range(5):
            pts = rng.normal(size=(3, 2))
            for mask in range(8):
                self.assertTrue(separable(pts, [(mask >> i) & 1 for i in range(3)]))
        quads = [rng.normal(size=(4, 2)) for _ in range(20)]
        quads += [np.array([[0, 0], [1, 1], [2, 2], [5, 0]], float),  # three collinear
                  np.array([[0, 0], [0, 0], [1, 2], [3, 1]], float)]  # repeated point
        for pts in quads:
            lam = np.linalg.svd(np.hstack([pts, np.ones((4, 1))]).T)[2][-1]   # null vector of the 3 x 4 matrix
            np.testing.assert_allclose(np.hstack([pts, np.ones((4, 1))]).T @ lam, 0, atol=1e-9)
            labels = [int(v > 1e-12) for v in lam]                            # I = {lambda > 0} gets label 1
            self.assertFalse(separable(pts, labels))


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNLinearModels(Printed):
    def test_n1_soft_threshold(self):
        from scipy.optimize import minimize_scalar
        rng = np.random.default_rng(2)
        for _ in range(10):
            x, y = rng.normal(size=8).tolist(), rng.normal(size=8).tolist()
            xm, ym = sum(x) / 8, sum(y) / 8
            sxy = sum((a - xm) * (b - ym) for a, b in zip(x, y))
            for lam in (0.0, 0.5 * abs(sxy), abs(sxy), 2 * abs(sxy) + 0.1):
                b, w = LM.lasso_1d(x, y, lam)
                best = minimize_scalar(lambda v: S.lasso_objective(x, y, ym - v * xm, v, lam),
                                       bracket=(-5, 5), tol=1e-12)
                self.assertLessEqual(S.lasso_objective(x, y, b, w, lam), best.fun + 1e-9)
                self.assertEqual(w == 0.0, abs(sxy) <= lam)
        self.assertEqual(LM.soft_threshold(7, 7), 0.0)
        self.assertGreater(LM.soft_threshold(7, 6.99), 0.0)

    def test_n2_separable_logistic(self):
        xs, ys = list(range(6)), [0, 0, 0, 1, 1, 1]
        rec = S.logistic_gd(xs, ys, 0.5, 5000, record=(100, 1000, 5000))
        for t, nrm, loss in ((100, "4.1122", "0.159824"), (1000, "10.6487", "0.043362"),
                             (5000, "18.0981", "0.011215")):
            b, w, L, _ = rec[t]
            self.num(math.hypot(b, w), nrm)
            self.num(L, loss)
        self.num(0.5, "0.5")
        norms = [math.hypot(*rec[t][:2]) for t in (100, 1000, 5000)]
        self.assertTrue(norms[0] < norms[1] < norms[2])
        X = [[float(v)] for v in xs]
        for c in (1.0, 10.0, 100.0):                           # theta_c = (-2.5 c, c)
            self.assertLessEqual(LM.logistic_loss(X, ys, [-2.5 * c, c]), math.log1p(math.exp(-c / 2)) + 1e-15)
            self.assertGreater(LM.logistic_loss(X, ys, [-2.5 * c, c]), 0.0)
        lam = 1 / 6
        reg = S.logistic_gd(xs, ys, 0.5, 5000, lam=lam, record=(1000, 5000))
        b, w, L, Lr = reg[5000]
        self.num(b, "-2.801524")
        self.num(w, "1.120610")
        self.num(math.hypot(b, w), "3.017334")
        self.num(L, "0.227146")
        self.num(Lr, "0.331793")
        self.num(-b / w, "2.5")
        for got, prev in zip(reg[5000][:2], reg[1000][:2]):
            self.assertAlmostEqual(got, prev, places=6)
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=1.0, tol=1e-12, max_iter=10000).fit(np.array(X), ys)
        self.assertAlmostEqual(float(m.intercept_[0]), b, places=5)
        self.assertAlmostEqual(float(m.coef_[0, 0]), w, places=5)
        self.assertAlmostEqual(lam, 1 / (1.0 * 6))           # C = 1, n = 6


class TestNModelEvaluation(Printed):
    Y = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
    SC = [0.95, 0.85, 0.80, 0.70, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10]

    def test_n1_trapezoid_equals_pair_count(self):
        import random
        rng = random.Random(3)
        for _ in range(50):
            n = rng.randint(4, 30)
            y = [rng.randint(0, 1) for _ in range(n)]
            if 0 < sum(y) < n:
                s = [float(rng.randint(0, 5)) for _ in range(n)]          # many ties
                self.assertAlmostEqual(S.trapezoid_area(EV.roc_points(y, s)), EV.roc_auc(y, s))
        self.assertAlmostEqual(S.trapezoid_area(EV.roc_points(self.Y, self.SC)), 20 / 24)

    def test_n2_constant_predictor(self):
        pi = sum(self.Y) / len(self.Y)
        const = [pi] * len(self.Y)
        for B in (2, 5, 10):
            self.assertAlmostEqual(EV.ece(self.Y, const, B), 0.0)
        self.num(pi, "0.4")
        self.num(EV.roc_auc(self.Y, const), "0.5")
        self.num(EV.brier(self.Y, const), "0.24")
        self.assertAlmostEqual(EV.brier(self.Y, const), pi * (1 - pi))
        self.num(EV.ece(self.Y, self.SC, 2), "0.135")
        self.num(EV.roc_auc(self.Y, self.SC), "0.833333")
        self.num(EV.brier(self.Y, self.SC), "0.18175")
        for eta in (0.1, 0.4, 0.8):                            # strictly proper: E(p - y)^2 minimized at p = eta
            f = [p * p - 2 * p * eta + eta for p in [i / 100 for i in range(101)]]
            self.assertEqual(f.index(min(f)), round(100 * eta))


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNFeatureEngineering(Printed):
    def test_n1_beta_posterior(self):
        from scipy.stats import beta
        m, ybar, n, k = 10, 0.2, 8, 3
        a, b = m * ybar, m * (1 - ybar)
        self.assertEqual((round(a), round(b)), (2, 8))
        self.assertAlmostEqual(beta.mean(a + k, b + n - k), 5 / 18)
        self.num(S.beta_posterior_mean(a, b, k, n), "0.277778")
        self.num(beta.mean(a, b), "0.2")
        rng = np.random.default_rng(4)
        for _ in range(20):
            m, ybar, n = rng.uniform(0.5, 50), rng.uniform(0.05, 0.95), int(rng.integers(1, 40))
            k = int(rng.integers(0, n + 1))
            self.assertAlmostEqual(S.beta_posterior_mean(m * ybar, m * (1 - ybar), k, n),
                                   (n * (k / n) + m * ybar) / (n + m))

    def test_n2_dummy_trap(self):
        rng = np.random.default_rng(5)
        K, n = 4, 30
        cat = np.concatenate([np.arange(K), rng.integers(0, K, n - K)])
        X = np.hstack([np.ones((n, 1)), np.eye(K)[cat]])
        v = np.array([1.0] + [-1.0] * K)
        np.testing.assert_allclose(X @ v, 0)
        self.assertEqual(np.linalg.matrix_rank(X), K)
        self.assertEqual(np.linalg.matrix_rank(X.T @ X), K)
        self.assertEqual(np.linalg.matrix_rank(X[:, :-1]), K)   # drop one one-hot column: full rank


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNKernel(Printed):
    def test_n1_distance(self):
        rng = np.random.default_rng(6)
        for _ in range(10):
            w, b, x0 = rng.normal(size=3), float(rng.normal()), rng.normal(size=3)
            xs = x0 - (w @ x0 + b) / (w @ w) * w
            self.assertAlmostEqual(float(w @ xs + b), 0.0)
            d = S.hyperplane_distance(w.tolist(), b, x0.tolist())
            self.assertAlmostEqual(float(np.linalg.norm(x0 - xs)), d)
            for _ in range(20):                                # any other point of the plane is farther
                u = rng.normal(size=3)
                u -= (u @ w) / (w @ w) * w
                self.assertGreaterEqual(float(np.linalg.norm(x0 - xs - u)), d - 1e-12)
            x1 = x0 + (1 - (w @ x0 + b)) / (w @ w) * w           # a point with w.x + b = 1
            self.assertAlmostEqual(S.hyperplane_distance(w.tolist(), b + 1, x1.tolist()), 2 / np.linalg.norm(w))
        self.assertAlmostEqual(S.hyperplane_distance([2, 0], -3 + 1, [2.0, 5.0]), 1.0)

    def test_n2_dual(self):
        from sklearn.svm import SVC
        for X, y in ((KN.HARD_X, KN.HARD_Y),
                     (np.vstack([KN.HARD_X, [[2.0, 0.0]]]), np.append(KN.HARD_Y, 1))):
            m = SVC(kernel="linear", C=1e8).fit(X, y)
            alpha = np.zeros(len(y))
            alpha[m.support_] = np.abs(m.dual_coef_[0])
            w = m.coef_[0]
            np.testing.assert_allclose(w, (alpha * y) @ X, atol=1e-6)
            self.assertAlmostEqual(float(alpha @ y), 0.0, places=6)
            # sklearn solves the dual only to ~1e-4, as the chapter notes (differences below 1e-3)
            self.assertAlmostEqual(float(w @ w), float(alpha.sum()), delta=1e-3)
            dual = alpha.sum() - 0.5 * (alpha * y) @ (X @ X.T) @ (alpha * y)
            self.assertAlmostEqual(float(dual), 0.5 * float(w @ w), delta=1e-3)   # strong duality
        self.assertAlmostEqual(float(alpha.sum()), 4.0, delta=1e-3)            # c2: alpha_1 = alpha_7 = 2
        r = KN.hard_margin_example()
        self.assertAlmostEqual(sum(r["alpha"]), 1.0, places=3)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNTrees(Printed):
    def test_n1_variance_and_bootstrap(self):
        for sigma2, rho, B in ((1.0, 0.3, 10), (2.5, 0.0, 7), (0.7, 0.9, 50)):
            cov = sigma2 * (rho * np.ones((B, B)) + (1 - rho) * np.eye(B))
            self.assertAlmostEqual(float(np.ones(B) @ cov @ np.ones(B)) / B ** 2, TR.bagged_variance(sigma2, rho, B))
            self.assertAlmostEqual(TR.bagged_variance(sigma2, rho, B), rho * sigma2 + (1 - rho) * sigma2 / B)
        for u in np.linspace(0, 0.5, 101):
            self.assertLessEqual(-u - u * u, math.log(1 - u) + 1e-15)
            self.assertLessEqual(math.log(1 - u), -u + 1e-15)
        self.num((1 - 1 / 100) ** 100, "0.366032")
        self.num(math.exp(-1), "0.367879")
        self.num(100 * math.exp(-1), "36.8")
        self.assertAlmostEqual((1 - 1e-6) ** 1e6, math.exp(-1), places=6)

    def test_n2_adaboost_from_exponential_loss(self):
        from scipy.optimize import minimize_scalar
        rng = np.random.default_rng(7)
        for _ in range(10):
            n = 12
            y = rng.choice([-1, 1], n)
            F = rng.normal(size=n)
            h = np.where(rng.random(n) < 0.7, y, -y)            # a weak learner, right ~70% of the time
            w = S.exp_loss_weights(F.tolist(), y.tolist())
            correct = (h == y).tolist()
            eps, alpha, new = TR.adaboost_round(w, correct)
            if not 0 < eps < 0.5:
                continue
            loss = lambda a: float(np.sum(np.exp(-y * (F + a * h))))
            self.assertAlmostEqual(minimize_scalar(loss, bracket=(0, 1), tol=1e-12).x, alpha, places=5)
            np.testing.assert_allclose(new, S.exp_loss_weights((F + alpha * h).tolist(), y.tolist()))
            z = sum(wi * math.exp(-alpha if c else alpha) for wi, c in zip(w, correct))
            self.assertAlmostEqual(z, 2 * math.sqrt(eps * (1 - eps)))


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNProbabilistic(Printed):
    def test_n1_elbo_gap(self):
        r = PM.elbo_check()
        for name in ("uniform", "estep"):
            self.assertAlmostEqual(r[name]["elbo"] + r[name]["kl"], r["ll"])
        self.assertAlmostEqual(r["estep"]["kl"], 0.0)
        self.assertGreater(r["uniform"]["kl"], 0.0)

    def test_n2_m_step_maximizes_q(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(30, 2))
        r = rng.dirichlet(np.ones(3), size=30)
        pi, mu, cov = PM.m_step(X, r, reg=0.0)
        np.testing.assert_allclose(pi, r.sum(0) / 30)

        def Q(pi_, mu_):
            from scipy.stats import multivariate_normal as mvn
            return sum(float(r[:, k] @ (np.log(pi_[k]) + mvn.logpdf(X, mu_[k], cov[k]))) for k in range(3))

        best = Q(pi, mu)
        for _ in range(20):
            p2 = rng.dirichlet(np.ones(3) * 50 * pi)
            m2 = mu + 0.05 * rng.normal(size=mu.shape)
            self.assertLess(Q(p2, mu), best)
            self.assertLess(Q(pi, m2), best)
        for k in range(3):                                     # gradient in mu_k vanishes
            g = np.linalg.inv(cov[k]) @ (r[:, k] @ (X - mu[k]))
            np.testing.assert_allclose(g, 0, atol=1e-10)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNUnsupervised(Printed):
    def test_n1_lloyd_monotone(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(60, 2)) + rng.choice([0, 4], size=(60, 1))
        C = X[:3].copy()
        lab = np.full(len(X), -1)
        history = []
        for _ in range(100):
            d = ((X[:, None] - C[None]) ** 2).sum(-1)
            new = d.argmin(1)
            keep = (lab >= 0) & (d[np.arange(len(X)), np.maximum(lab, 0)] <= d.min(1))
            new[keep] = lab[keep]                              # ties keep the current cluster
            history.append(float(d[np.arange(len(X)), new].sum()))
            if np.array_equal(new, lab):
                break
            lab = new
            C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(3)])
            history.append(float(((X - C[lab]) ** 2).sum()))
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(history, history[1:])))
        self.assertLess(len(history), 200)
        js = [s[2] for s in US.lloyd_example()]
        self.num(js[0], "47.2")
        self.num(js[1], "21.25")
        self.num(js[2], "6.6667")

    def test_n2_reconstruction_error(self):
        rng = np.random.default_rng(10)
        X = rng.normal(size=(50, 5)) @ rng.normal(size=(5, 5))
        X -= X.mean(0)
        S_ = X.T @ X / 49
        for r in (1, 2, 4):
            W = np.linalg.qr(rng.normal(size=(5, r)))[0]
            err = float(((X - X @ W @ W.T) ** 2).sum())
            self.assertAlmostEqual(err, 49 * (np.trace(S_) - np.trace(W.T @ S_ @ W)))
            Z = X @ W
            self.assertAlmostEqual(float(np.trace(np.cov(Z.T, ddof=1).reshape(r, r))), float(np.trace(W.T @ S_ @ W)))

    def test_n3_ward(self):
        rng = np.random.default_rng(11)
        for _ in range(10):
            A, B = rng.normal(size=(5, 3)), rng.normal(size=(3, 3)) + 2
            sse = lambda P: float(((P - P.mean(0)) ** 2).sum())
            inc = sse(np.vstack([A, B])) - sse(A) - sse(B)
            self.assertAlmostEqual(inc, 5 * 3 / 8 * float(((A.mean(0) - B.mean(0)) ** 2).sum()))
        self.num(S.ward_cost([0, 1], [3]), "4.166667")
        self.num(S.sse_1d([0, 1, 3]), "4.666667")
        self.num(S.sse_1d([0, 1]), "0.5")
        self.num(2.5, "2.5")
        self.assertAlmostEqual(S.ward_cost([0, 1], [3]), S.sse_1d([0, 1, 3]) - S.sse_1d([0, 1]) - S.sse_1d([3]))


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestNTimeSeries(Printed):
    def test_n1_ar1_unrolled(self):
        rng = np.random.default_rng(12)
        phi, y0 = 0.7, 1.3
        eps = rng.normal(size=10)
        y = y0
        for h in range(1, 11):
            y = phi * y + eps[h - 1]
            unrolled = phi ** h * y0 + sum(phi ** j * eps[h - 1 - j] for j in range(h))
            self.assertAlmostEqual(y, unrolled)
            self.assertAlmostEqual(sum(phi ** (2 * j) for j in range(h)), (1 - phi ** (2 * h)) / (1 - phi ** 2))
        self.assertAlmostEqual(S.ar1_forecast_variance(0.7, 1, math.inf), 1 / 0.51)

    def test_n2_ses_weights(self):
        rng = np.random.default_rng(13)
        for alpha in (0.2, 0.5, 1.0):
            y, l0 = rng.normal(size=7), 3.0
            _, level = TS.ses(y, alpha, level0=l0)
            wts, w0 = S.ses_weights(alpha, len(y))
            self.assertAlmostEqual(float(level), sum(w * y[-1 - j] for j, w in enumerate(wts)) + w0 * l0)
            self.assertAlmostEqual(sum(wts) + w0, 1.0)
        wts, w0 = S.ses_weights(0.2, 4)
        for got, txt in zip(wts + [w0], ("0.2", "0.16", "0.128", "0.1024", "0.4096")):
            self.num(got, txt)
        y = [10.0, 14.0, 12.0, 16.0]
        self.num(sum(w * y[-1 - j] for j, w in enumerate(wts)) + w0 * 10, "12.032")
        self.assertEqual(round(100 * w0), 41)

    def test_n3_pinball_quantile(self):
        from scipy.integrate import quad
        from scipy.optimize import minimize_scalar
        q = 0.9
        for a in (0.5, 2.0, 3.0):
            num = quad(lambda t: max(q * (t - a), (q - 1) * (t - a)) * math.exp(-t), 0, math.inf)[0]
            self.assertAlmostEqual(num, S.expected_pinball_exp1(a, q))
        best = minimize_scalar(lambda a: S.expected_pinball_exp1(a, q), bounds=(0, 10), method="bounded",
                               options={"xatol": 1e-10})
        self.assertAlmostEqual(best.x, math.log(10), places=6)
        self.num(q, "0.9")
        self.num(math.log(10), "2.302585")
        self.num(S.expected_pinball_exp1(math.log(10), q), "0.230259")
        self.assertAlmostEqual(S.expected_pinball_exp1(math.log(10), q), 0.1 * math.log(10))
        self.num(1 - q, "0.1")
        y = np.random.default_rng(14).normal(size=4001)       # empirical: minimizer is the sample quantile
        for qq in (0.1, 0.5, 0.8):
            grid = np.linspace(-2, 2, 801)
            losses = [float(TS.pinball(y, np.full_like(y, g), qq)) for g in grid]
            self.assertAlmostEqual(grid[int(np.argmin(losses))], float(np.quantile(y, qq)), delta=0.01)


if __name__ == "__main__":
    unittest.main()
