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

# ================================================================ [A] exercises (applied)
import re  # noqa: E402

from aiguide.memo import memo_module  # noqa: E402
from aiguide.refplatform import reference_numbers  # noqa: E402

SM = memo_module(S)                                    # the experiments are cached on disk
CHECKED: set = set()                                   # every \num{...} string verified by a test of this class
BLOCK = re.compile(r"\\begin\{solution\}\{([a-z0-9-]+:a\d+)\}(.*?)\\end\{solution\}", re.S)

# \num{...} strings of the [A] blocks that no experiment of this module produces: they are copied from the exercise
# statement, from a table of the chapter (the chapter's own tests assert them), or are definitions and formulas.
EXEMPT = {
    # exercise statements
    "0.06", "0.3", "0.6", "0.03", "0.01", "0.05", "0.1", "0.12", "0.04", "0.5", "2500", "1000", "5", "10",
    # chapter tables (asserted by the chapters' tests)
    "0.161", "0.120", "0.0514", "0.110", "0.074", "0.225", "0.997", "1.000", "0.30", "0.10", "0.35", "0.25", "0.40",
    "0.15", "0.20", "0.0000", "0.000",
    # definitions, thresholds and derived by hand in the solution
    "0.9", "0.99", "0.02", "0.0173", "0.2",
}


class TestApplied(Printed):
    def num(self, value: float, printed: str):
        super().num(value, printed)
        CHECKED.add(printed)

    def sci(self, value: float, printed: str):
        mant, _, exp = printed.partition("e")
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        self.assertLessEqual(abs(value - float(printed)), 0.5 * 10 ** -decimals * 10 ** int(exp) * 1.0001, msg=printed)
        for path, text in TEXTS.items():
            self.assertIn(r"\num{%s}" % printed, text, msg=f"{printed} missing in {path}")
        CHECKED.add(printed)

    def ints(self, *values):
        """Each integer appears as a whole number (in $..$ or \\num{..}) in both files; it is then counted as checked."""
        for v in values:
            for text in TEXTS.values():
                self.assertRegex(text, r"(?<![\d.])%s(?![\d.]\d)" % v, msg=str(v))
            CHECKED.add(str(v))

    def default(self, fn, name, value):
        """A printed experiment setting equals the function's default argument."""
        import inspect
        self.assertEqual(inspect.signature(fn).parameters[name].default, value, msg=name)
        CHECKED.add(str(value))

    # ------------------------------------------------------------ learning-framework
    @reference_numbers
    def test_lf_a1_churn_leak(self):
        r = SM.churn_leak_experiment()
        for k, printed in (("all_random", "0.9998"), ("post_alone", "0.9998"), ("id_random", "0.871"), ("id_group", "0.503"),
                           ("id_time", "0.891"), ("legit_random", "0.768"), ("legit_group", "0.763"), ("legit_time", "0.771")):
            self.num(r[k], printed)
        for k, printed in (("legit_group", "0.76"), ("legit_time", "0.77"), ("id_random", "0.87"), ("id_group", "0.50")):
            self.num(r[k], printed)
        self.assertEqual(r["rows"], 12000)
        self.default(S.churn_leak_experiment, "customers", 3000)
        self.assertGreater(r["id_random"] - r["id_group"], 0.3)             # the id leaks only under a random split
        self.assertGreater(r["id_time"], 0.8)                               # a time split alone does not remove it
        self.assertLess(abs(r["legit_random"] - r["legit_group"]), 0.01)    # the legitimate features are not hurt
        self.ints(4)

    def test_lf_a2_ridge_bias_variance(self):
        r = SM.ridge_bias_variance()
        for lam, bias, var, test, dof in ((1e-06, "4.6e-8", "0.0649", "0.1549", "11.2"), (1e-04, "1.9e-5", "0.0529", "0.1429", "9.3"),
                                          (1e-02, "0.00278", "0.0383", "0.1311", "6.9"), (1.0, "0.1105", "0.0200", "0.2205", "4.0")):
            x = r[lam]
            (self.sci if "e" in bias else self.num)(x["bias2"], bias)
            self.num(x["variance"], var)
            self.num(x["test_mse"], test)
            self.num(x["dof"], dof)
            self.assertAlmostEqual(x["test_mse"], x["bias2"] + x["variance"] + 0.3 ** 2, places=9)
        self.num(0.3 ** 2, "0.09")
        self.assertEqual(min(r, key=lambda k: r[k]["test_mse"]), 1e-02)
        for a, b in ((1e-06, 1e-04), (1e-04, 1e-02), (1e-02, 1.0)):
            self.assertLess(r[a]["bias2"], r[b]["bias2"])
            self.assertGreater(r[a]["variance"], r[b]["variance"])

    def test_lf_a3_erm_sample_size(self):
        n, probs = SM.smallest_n_erm()
        self.assertEqual(n, 446)
        self.num(probs[446], "0.00998")
        self.num(probs[445], "0.01005")
        self.assertEqual(LT.finite_class_samples(2, 0.03, 0.01), 3329)
        self.num(3329 / 446, "7.5")
        self.printed_all(r"\num{3329}")

    def printed_all(self, *strings):
        for text in TEXTS.values():
            for s in strings:
                self.assertIn(s, text, msg=s)
        for s in strings:
            m = re.fullmatch(r"\\num\{(.*)\}", s)
            if m:
                CHECKED.add(m.group(1))

    # ------------------------------------------------------------ linear-models
    def test_lm_a1_learning_rate_and_condition_number(self):
        x = [1.0, 2.0, 3.0, 4.0]
        lmax, lmin = SM.hessian_eigs(x)
        self.num(lmax, "16.70")
        self.num(lmin, "0.299")
        self.num(lmax / lmin, "55.8")
        self.num(2 / lmax, "0.1198")
        self.num(2 / (lmax + lmin), "0.1176")
        y = [2.0, 3.0, 5.0, 6.0]
        self.assertEqual([SM.gd_steps_to(x, y, lr) for lr in (0.01, 0.05, 0.1, 0.12)], [723, 144, 72, None])
        xs = SM.standardize(x)
        self.assertAlmostEqual(SM.hessian_eigs(xs)[0], 2.0, places=9)
        self.assertAlmostEqual(SM.hessian_eigs(xs)[1], 2.0, places=9)
        self.assertEqual([SM.gd_steps_to(xs, y, lr) for lr in (0.01, 0.05, 0.1, 0.12, 0.5, 1.0)], [415, 80, 38, 31, 1, None])
        self.ints(723, 144, 72, 415, 80, 38, 31, 1)

    def test_lm_a2_ridge_penalizes_the_intercept(self):
        x, y = [1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 5.0, 6.0]
        X = [[v] for v in x]
        y2 = [v + 100 for v in y]
        a, b = LM.ridge(X, y, 1.0), SM.ridge_penalized_intercept(x, y, 1.0)
        a2, b2 = LM.ridge(X, y2, 1.0), SM.ridge_penalized_intercept(x, y2, 1.0)
        for v, printed in ((a[0], "1.0833"), (a[1], "1.1667"), (b[0], "0.4727"), (b[1], "1.3636"), (a2[0], "101.0833"),
                           (a2[1], "1.1667"), (b2[0], "44.11"), (b2[1], "19.55"), (a2[0], "101.08"), (LM.ols(X, y)[0], "0.5"),
                           (LM.ols(X, y)[1], "1.4"), (LM.ols(X, y2)[0], "100.5"), (b2[1] - b[1], "18.2")):
            self.num(v, printed)
        self.assertAlmostEqual(a2[1], a[1], places=9)                       # translation invariance holds for the chapter's ridge
        self.assertAlmostEqual(a2[0] - a[0], 100.0, places=9)
        self.assertGreater(abs(b2[1] - b[1]), 10)                           # and fails for the colleague's version

    def test_lm_a3_polynomial_degree(self):
        r = SM.poly_degree_experiment()
        ols, ridge = r["ols"], r["ridge"]
        self.num(ols[1][0], "0.30")
        self.num(ols[12][0], "0.0165")
        self.assertEqual(min(ols, key=lambda d: ols[d][1]), 4)
        self.num(ols[4][1], "0.0500")
        self.num(ols[5][1], "0.0662")
        self.num(ols[12][1], "0.0690")
        self.num(ols[3][1], "0.0510")
        train = [ols[d][0] for d in range(5, 13)]
        self.assertEqual(train, sorted(train, reverse=True))
        for lam, printed in ((1e-06, "0.0668"), (1e-04, "0.0570"), (1e-03, "0.0524"), (1e-02, "0.0624"), (1.0, "0.2092")):
            self.num(ridge[lam][1], printed)
        self.assertEqual(min(ridge, key=lambda k: ridge[k][1]), 1e-03)

    # ------------------------------------------------------------ model-evaluation
    @reference_numbers
    def test_me_a1_leaky_evaluation(self):
        r = SM.leaky_evaluation()
        lk, ok = r["leaky"], r["correct"]
        for v, printed in ((lk["test_f1"], "0.88"), (r["smote_first_only"], "0.82"), (ok["test_f1"], "0.18"),
                           (r["flag_everyone"], "0.19"), (lk["cv_best"], "0.880"), (lk["cv_mean"], "0.795"),
                           (ok["cv_best"], "0.198"), (ok["cv_mean"], "0.171"), (ok["test_f1_threshold_on_test"], "0.207"),
                           (ok["test_f1"], "0.176"), (100 * r["base_rate"], "10.6")):
            self.num(v, printed)
        self.assertEqual(ok["test_positives"], 21)
        self.assertAlmostEqual(lk["test_positive_share"], 0.5, places=6)
        self.assertGreater(lk["test_f1"], 0.8)
        self.assertLess(ok["test_f1"], r["flag_everyone"])
        self.ints(200, 21)

    @reference_numbers
    def test_me_a2_undersampling_calibration(self):
        r = SM.undersampling_calibration()
        raw, shift, platt, oracle = r["raw"], r["prior_shift"], r["platt"], r["oracle"]
        for v, printed in ((raw["mean"], "0.287"), (raw["ece"], "0.267"), (raw["brier"], "0.1412"), (shift["mean"], "0.0199"),
                           (shift["ece"], "0.00036"), (shift["brier"], "0.0173"), (platt["ece"], "0.00048"),
                           (platt["brier"], "0.0173"), (platt["ab"][0] if "ab" in platt else r["platt_ab"][0], "1.00"),
                           (r["platt_ab"][1], "-3.91"), (math.log(0.02 / 0.98), "-3.89"), (oracle["ece"], "0.0005"),
                           (oracle["brier"], "0.01727"), (r["n_balanced"], "3988")):
            self.num(v, printed)
        self.assertLess(shift["ece"], 0.001)
        self.assertLess(platt["ece"], 0.001)
        self.assertAlmostEqual(shift["brier"], oracle["brier"], places=4)

    def test_me_a3_offer_threshold(self):
        self.num(SM.uplift_threshold(100, 0.3, 2400), "0.1389")
        self.num(SM.uplift_threshold(100, 1.0, 2400), "0.0417")
        self.num(SM.uplift_threshold(100, 0.3, 2400) / SM.uplift_threshold(100, 1.0, 2400), "3.33")
        send, keep = SM.offer_costs(0.1389, 100, 0.3, 2400)
        self.assertAlmostEqual(send, keep, delta=0.5)                       # indifferent at the threshold
        self.assertLess(SM.offer_costs(0.5, 100, 0.3, 2400)[0], SM.offer_costs(0.5, 100, 0.3, 2400)[1])
        self.assertGreater(SM.offer_costs(0.05, 100, 0.3, 2400)[0], SM.offer_costs(0.05, 100, 0.3, 2400)[1])
        self.assertEqual(SM.offer_costs(0.5, 100, 0.3, 2400)[1], 0.5 * 2400)
        self.ints(2400)

    # ------------------------------------------------------------ feature-engineering
    @reference_numbers
    def test_fe_a1_leaky_feature_pipeline(self):
        r = SM.leaky_feature_pipeline()
        self.num(r["all_leaks"]["mean"], "1.000")
        self.num(r["encoding_only"]["mean"], "1.000")
        self.num(r["selection_only"]["mean"], "0.760")
        self.num(r["selection_only"]["sd"], "0.011")
        self.num(r["scaling_only"]["mean"], "0.521")
        self.num(r["scaling_only"]["sd"], "0.026")
        self.num(r["correct"]["mean"], "0.487")
        self.num(r["correct"]["sd"], "0.031")
        self.assertGreater(r["encoding_only"]["mean"], r["selection_only"]["mean"] + 0.2)
        self.assertGreater(r["selection_only"]["mean"], r["scaling_only"]["mean"] + 0.2)
        self.assertLess(abs(r["correct"]["mean"] - 0.5), 0.05)
        self.ints(30)

    @reference_numbers
    def test_fe_a2_imputation(self):
        r = SM.imputation_experiment()
        o, i = r["original"], r["informative"]
        for v, printed in ((o["mean"], "0.7002"), (o["median"], "0.7001"), (o["zero"], "0.6998"), (o["median_indicator"], "0.7002"),
                           (100 * o["missing_share"], "4.6"), (100 * o["churn_if_missing"], "21.6"), (100 * o["churn_if_present"], "17.8"),
                           (i["mean"], "0.6994"), (i["median"], "0.6962"), (i["zero"], "0.6960"), (i["median_indicator"], "0.7645"),
                           (100 * i["missing_share"], "9.0"), (100 * i["churn_if_missing"], "59.7"), (100 * i["churn_if_present"], "13.9"),
                           (i["median_indicator"] - i["median"], "0.07"), (i["median_indicator"], "0.765"), (i["median"], "0.696"),
                           (o["mean"], "0.700")):
            self.num(v, printed)
        self.assertLess(max(o[k] for k in ("mean", "median", "zero", "median_indicator")) -
                        min(o[k] for k in ("mean", "median", "zero", "median_indicator")), 0.001)
        self.printed_all(r"\num{0.001}")
        self.assertGreater(i["median_indicator"] - max(i[k] for k in ("mean", "median", "zero")), 0.06)

    def test_fe_a3_power_transform(self):
        r = SM.power_transform_spend()
        self.num(r["raw_skew"], "1.811")
        self.num(r["log_skew"], "0.190")
        self.num(r["box-cox"]["lambda"], "-0.146")
        self.num(r["yeo-johnson"]["lambda"], "-0.152")
        self.num(r["box-cox"]["skew"], "0.0032")
        self.num(r["yeo-johnson"]["skew"], "0.0034")
        self.num(r["box-cox"]["skew"], "0.003")
        self.assertLess(abs(r["box-cox"]["skew"]), r["log_skew"] / 10)

    # ------------------------------------------------------------ kernel-instance
    @reference_numbers
    def test_ki_a1_unit_change(self):
        r = SM.knn_unit_change()
        self.num(r["validated"], "0.1656")
        self.num(r["global_scaler"], "0.166")
        self.num(r["unit_change"], "0.505")
        self.assertLess(abs(r["global_scaler"] - r["validated"]), 0.001)
        self.assertGreater(r["unit_change"], 0.45)
        self.default(S.knn_unit_change, "n_test", 5000)

    @reference_numbers
    def test_ki_a2_svm_grid(self):
        r = SM.svm_grid_cv()
        rows = r["rows"]
        self.assertTrue(all(x["gamma"] == 10.0 for x in rows))
        self.assertEqual([x["C"] for x in rows], [1.0, 0.1, 1.0, 0.1, 1.0])
        for x, cv, te in zip(rows, ("0.131", "0.148", "0.105", "0.147", "0.130"), ("0.126", "0.1235", "0.116", "0.1228", "0.1192")):
            self.num(x["cv_error"], cv)
            self.num(x["test_error"], te)
        self.num(r["mean_cv"], "0.132")
        self.num(r["mean_test"], "0.1215")
        self.assertLess(abs(r["mean_test"] - 0.120), 0.002)
        self.printed_all(r"\num{0.002}")
        self.assertTrue(any(v > 0.2 for x in rows for v in x["grid"].values()))
        self.ints(5, 10000)

    @reference_numbers
    def test_ki_a3_sample_size_and_knn(self):
        r = SM.xor_sample_size()
        for n, poly, rbf, ex_p, ex_r in ((400, "0.178", "0.133", "0.078", "0.033"), (1000, "0.155", "0.120", "0.055", "0.020"),
                                         (4000, "0.132", "0.112", "0.032", "0.012"), (10000, "0.124", "0.107", "0.024", "0.007")):
            self.num(r[n]["poly2"], poly)
            self.num(r[n]["rbf10"], rbf)
            self.num(r[n]["poly2"] - 0.10, ex_p)
            self.num(r[n]["rbf10"] - 0.10, ex_r)
        sizes = [400, 1000, 4000, 10000]
        self.num(SM.excess_error_slope(sizes, [r[n]["poly2"] for n in sizes]), "-0.37")
        self.num(SM.excess_error_slope(sizes, [r[n]["rbf10"] for n in sizes]), "-0.47")
        k = SM.knn_xor()
        for kk, printed in ((1, "0.193"), (5, "0.125"), (15, "0.120"), (51, "0.123"), (151, "0.130")):
            self.num(k[kk], printed)
        self.assertEqual(min(k, key=k.get), 15)
        self.ints(4000)

    # ------------------------------------------------------------ trees-ensembles
    @reference_numbers
    def test_te_a1_customer_id_importance(self):
        r = SM.importance_customer_id()
        imp, perm, sd = r["impurity"], r["perm_mean"], r["perm_std"]
        for col, printed in (("monthly_spend", "0.247"), ("customer_id", "0.246"), ("tenure_months", "0.180"),
                             ("days_since_login", "0.156"), ("support_calls_90d", "0.078"), ("region", "0.061"), ("plan", "0.033")):
            self.num(imp[col], printed)
        for col, printed in (("tenure_months", "0.078"), ("support_calls_90d", "0.072"), ("plan", "0.054"), ("region", "0.024"),
                             ("days_since_login", "0.020"), ("customer_id", "0.016"), ("monthly_spend", "0.015")):
            self.num(perm[col], printed)
        self.num(sd["customer_id"], "0.009")
        self.assertEqual(r["rank"]["customer_id"], 2)
        self.assertEqual(sorted(perm, key=perm.get, reverse=True).index("customer_id"), 5)      # 6th of 7
        self.assertLess(perm["customer_id"], 2 * sd["customer_id"])
        self.num(r["id_auc_alone"], "0.495")
        for key, printed in ((("base", 1), "0.658"), (("id", 1), "0.669"), (("noise", 1), "0.666"),
                             (("base", 20), "0.681"), (("id", 20), "0.684"), (("noise", 20), "0.681")):
            self.num(r["cv_auc"][key], printed)
        spread = [r["cv_auc"][k] for k in (("base", 1), ("id", 1), ("noise", 1))]
        self.assertLess(max(spread) - min(spread), 0.012)
        self.num(0.011, "0.011")
        self.ints(7)

    @reference_numbers
    def test_te_a2_boosting_early_stopping(self):
        r = SM.boosting_early_stopping()
        for lr, ll, builtin, test_ll, test_last in ((0.3, 8, 17, "0.742", "0.703"), (0.1, 25, 33, "0.739", "0.716"),
                                                   (0.03, 98, 91, "0.742", "0.728")):
            x = r[lr]
            self.assertEqual((x["ll_round"], x["builtin_rounds"]), (ll, builtin))
            self.num(x["test_auc_at_ll"], test_ll)
            self.num(x["test_auc_last"], test_last)
            self.assertEqual(x["auc_round"], 1)
        self.assertTrue(r[0.3]["ll_round"] < r[0.1]["ll_round"] < r[0.03]["ll_round"])
        self.assertAlmostEqual(98 / 8, 12.25)
        self.default(S.boosting_early_stopping, "max_iter", 1500)
        self.ints(8, 25, 98, 17, 33, 91)

    @reference_numbers
    def test_te_a3_forest_correlation(self):
        r = SM.forest_correlation()
        for mf, rho, tree, oob, test, var in ((1, "0.131", "0.548", "0.621", "0.687", "0.1504"), (3, "0.142", "0.550", "0.632", "0.681", "0.1570"),
                                              (None, "0.153", "0.549", "0.627", "0.670", "0.1604")):
            x = r[mf if mf is not None else 6]
            self.num(x["rho"], rho)
            self.num(x["tree_auc"], tree)
            self.num(x["oob_auc"], oob)
            self.num(x["test_auc"], test)
            self.num(x["tree_var"], var)
        for mf, printed in ((1, "0.0196"), (3, "0.0223"), (6, "0.0246")):
            self.num(r[mf]["rho"] * r[mf]["tree_var"], printed)
        self.num(r[1]["tree_auc"], "0.548")
        self.num(r[3]["tree_auc"], "0.550")
        self.assertTrue(0.62 <= min(r[k]["oob_auc"] for k in (1, 3, 6)) and max(r[k]["oob_auc"] for k in (1, 3, 6)) <= 0.64)
        self.printed_all(r"\num{0.62}", r"\num{0.63}")
        self.assertTrue(r[1]["rho"] < r[3]["rho"] < r[6]["rho"])
        self.assertTrue(r[1]["test_auc"] > r[3]["test_auc"] > r[6]["test_auc"])
        self.default(S.forest_correlation, "pairs", 2000)
        self.ints(6)

    # ------------------------------------------------------------ probabilistic-models
    @reference_numbers
    def test_pm_a1_confident_errors(self):
        r = SM.nb_confident_errors()
        self.num(100 * r[0]["share"], "43.1")
        self.num(100 * r[0]["error"], "0.31")
        self.num(100 * r[4]["share"], "58.7")
        self.num(100 * r[4]["error"], "3.2")
        self.num(100 * r["isotonic"]["share"], "24.3")
        self.num(100 * r["isotonic"]["error"], "0.78")
        self.assertEqual(r["dedup"], r[0])
        self.default(S.nb_confident_errors, "n_test", 20000)
        self.assertGreater(r[4]["error"], 3 * 0.01)
        self.assertLess(r["isotonic"]["error"], 0.01)

    @reference_numbers
    def test_pm_a2_em_restarts(self):
        r = SM.em_restarts()
        self.assertEqual(len(r["finals"]), 100)
        self.num(r["best"], "-3628.8")
        counts = {float(k): v for k, v in r["counts"].items()}
        self.assertEqual(counts[-3628.8], 90)
        self.assertEqual(sorted(counts.items(), reverse=True)[1:],
                         [(-3824.3, 1), (-3827.4, 5), (-3827.5, 2), (-3827.6, 1), (-3827.8, 1)])
        for printed in ("-3824.3", "-3827.4", "-3827.5", "-3827.6", "-3827.8"):
            self.printed_all(r"\num{%s}" % printed)
        self.num(r["kmeans_ll"], "-3628.8")
        self.assertEqual(r["kmeans_iters"], 29)
        self.assertEqual((round(3824.3 - 3628.8), round(3827.8 - 3628.8)), (196, 199))
        self.printed_all(r"\num{196}", r"\num{199}")
        self.ints(90, 100, 10, 29)

    @reference_numbers
    def test_pm_a3_semi_supervised_nb(self):
        r = SM.semi_supervised_nb(weights=(1.0,))
        self.num(r["labeled_only"], "0.161")
        self.num(r[1.0], "0.083")
        self.assertLess(r[1.0], 0.110)                                      # better than 100 labeled documents per class (table)
        self.num(r[1.0], "0.083")
        self.printed_all(r"\num{0.0514}", r"\num{0.110}", r"\num{0.074}")
        self.ints(20, 50)

    # ------------------------------------------------------------ unsupervised
    @reference_numbers
    def test_us_a1_tsne_report(self):
        r = SM.tsne_report_check()
        self.num(r["original"]["spread_B_over_A"], "10.1")
        self.num(r["original"]["dist_AC_over_AB"], "10.0")
        for perp, spread, dist, overlap in ((5, "1.02", "0.96", 40), (30, "1.12", "1.23", 44), (100, "1.28", "3.10", 30)):
            self.num(r[perp]["spread_B_over_A"], spread)
            self.num(r[perp]["dist_AC_over_AB"], dist)
            self.assertEqual(round(100 * r[perp]["neighbour_overlap"]), overlap)
        self.num(r[30]["spread_B_over_A"], "1.1")
        self.num(min(r[p]["dist_AC_over_AB"] for p in (5, 30, 100)), "0.96")
        self.num(r[100]["dist_AC_over_AB"], "3.1")
        self.assertGreater(r["original"]["spread_B_over_A"] / max(r[p]["spread_B_over_A"] for p in (5, 30, 100)), 7)
        self.ints(10, 40, 44, 30)

    @reference_numbers
    def test_us_a2_dbscan_knee(self):
        r = SM.dbscan_knee()
        eq, th = r["equal"], r["thin"]
        self.num(eq["eps"], "0.084")
        self.assertEqual(eq["clusters"], 3)
        self.num(100 * eq["noise"], "1.7")
        self.num(eq["ari"], "0.759")
        self.assertEqual(th["n"], 375)
        self.num(th["median_kdist"][0], "0.061")
        self.num(th["median_kdist"][1], "0.137")
        self.num(th["eps"], "0.102")
        self.assertEqual(th["clusters"], 5)
        self.num(th["ari"], "0.940")
        self.num(100 * th["noise"], "10.4")
        self.assertEqual(round(100 * th["noise"] * th["n"] / 75), 52)
        sweep = {e: (ari, nc) for e, ari, nc, _, _ in th["sweep"]}
        for e, printed in ((0.10, "0.940"), (0.15, "0.932"), (0.20, "0.958"), (0.25, "1.000"), (0.30, "1.000"), (0.35, "1.000"), (0.40, "0.000")):
            self.num(sweep[e][0], printed)
        self.assertEqual([sweep[e][1] for e in (0.25, 0.30, 0.35)], [2, 2, 2])
        self.assertEqual(sweep[0.40][1], 1)
        for e, printed in ((0.10, "0.997"), (0.15, "1.000"), (0.30, "1.000")):
            self.num({a: b for a, b, *_ in eq["sweep"]}[e], printed)
        self.printed_all(r"\num{0.137}")
        self.ints(600, 375, 52)

    @reference_numbers
    def test_us_a3_pca_before_kmeans(self):
        r = SM.pca_kmeans()
        for key, printed in (("raw", "0.9058"), (2, "0.9071"), (5, "0.9084"), (10, "0.9059"), (50, "0.9058"), ("plane", "0.9059")):
            self.num(r[key], printed)
        for key, printed in (("raw", "0.906"), (2, "0.907"), (5, "0.908"), (10, "0.906"), (50, "0.906")):
            self.num(r[key], printed)
        self.num(r["eig"][0], "55.5")
        self.num(r["eig"][1], "24.0")
        for e in r["eig"][2:]:
            self.assertTrue(1.2 <= e <= 1.4, msg=str(e))
        self.printed_all(r"\num{1.2}", r"\num{1.4}")
        self.num(100 * r["noise_dims_share"], "37.6")
        self.assertLess(max(r[k] for k in (2, 5, 10, 50, "raw")) - min(r[k] for k in (2, 5, 10, 50, "raw")), 0.003)

    # ------------------------------------------------------------ time-series
    @reference_numbers
    def test_ts_a1_random_cv_forecast(self):
        r = SM.random_cv_forecast_report()
        self.num(r["random_leak"], "0.260")
        self.num(r["random_clean"], "0.406")
        self.num(r["rolling_gbm"], "0.412")
        self.num(r["rolling_oracle"], "0.387")
        self.num(r["oracle_all_rows"], "0.383")
        self.assertLess(r["random_leak"], r["oracle_all_rows"])             # below the floor: impossible without a leak
        self.assertGreater(r["random_clean"], r["oracle_all_rows"])
        self.printed_all(r"\num{0.25}", r"\num{0.41}")

    @reference_numbers
    def test_ts_a2_horizon(self):
        r = SM.horizon_experiment()
        for g, d, rec in ((1, "0.4093", "0.4093"), (7, "0.4081", "0.4146"), (14, "0.4129", "0.4177"), (28, "0.4120", "0.4251")):
            self.num(r["direct"][g], d)
            self.num(r["recursive"][g], rec)
        for g, d, rec in ((1, "0.409", "0.409"), (7, "0.408", "0.415"), (14, "0.413", "0.418"), (28, "0.412", "0.425")):
            self.num(r["direct"][g], d)
            self.num(r["recursive"][g], rec)
        self.num(r["direct"][28], "0.41")
        self.assertTrue(r["recursive"][1] < r["recursive"][7] < r["recursive"][14] < r["recursive"][28])
        self.assertTrue(all(v > 0.387 for g in (1, 7, 14, 28) for v in (r["direct"][g], r["recursive"][g])))

    @reference_numbers
    def test_ts_a3_interval_recalibration(self):
        r = SM.interval_recalibration()
        for v, printed in ((100 * r["val_above"], "10.4"), (100 * r["val_below"], "13.7"), (100 * r["val_above_slow"], "7.1"),
                           (100 * r["val_below_slow"], "46.4"), (r["shift_upper"], "0.50"),
                           (100 * r["before"]["coverage"], "70.6"), (100 * r["after"]["coverage"], "78.7"),
                           (100 * r["before"]["coverage_slow"], "32.1"), (100 * r["after"]["coverage_slow"], "92.0"),
                           (100 * r["after_by_group"]["coverage_slow"], "81.3"), (100 * r["after_by_group"]["coverage"], "77.3")):
            self.num(v, printed)
        self.assertLess(abs(r["shift_lower"]), 1e-4)
        self.assertGreater(r["after"]["coverage_slow"], 0.9)

    # ------------------------------------------------------------ every printed number is accounted for
    def test_zz_every_printed_number_is_accounted_for(self):
        from aiguide.refplatform import on_reference
        if not on_reference():
            self.skipTest("REFPLATFORM: the platform-bound tests above did not run")
        printed = set()
        for text in TEXTS.values():
            for _, body in BLOCK.findall(text):
                printed |= set(re.findall(r"\\num\{([^}]*)\}", body))
        # blocks of other parts of this fragment are included in TEXTS: only the [A] blocks of this appendix matter
        missing = sorted(printed - CHECKED - EXEMPT - ALREADY_CHECKED_BY_OTHER_TESTS)
        self.assertEqual(missing, [], msg="numbers printed in [A] blocks that no test checks")


ALREADY_CHECKED_BY_OTHER_TESTS: set = set()


if __name__ == "__main__":
    unittest.main()
