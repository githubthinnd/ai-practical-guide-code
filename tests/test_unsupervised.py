"""Reproduce every number printed in the chapter "Unsupervised Learning" (scikit-learn 1.7.2, SciPy, NumPy in code/.venv)."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/machine-learning/unsupervised"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestKMeans(unittest.TestCase):
    def test_lloyd_worked_example(self):
        from aiguide import unsupervised as U
        steps = U.lloyd_example()
        self.assertEqual(len(steps), 4)
        self.assertEqual(steps[0][0], [0, 1, 1, 1, 1, 1])
        self.assertEqual(steps[0][1], [1.0, 6.6])
        self.assertAlmostEqual(steps[0][2], 47.2)
        self.assertAlmostEqual((2 + 4 + 8 + 9 + 10) / 5, 6.6)
        self.assertAlmostEqual(4.6 ** 2 + 2.6 ** 2 + 1.4 ** 2 + 2.4 ** 2 + 3.4 ** 2, 47.2)
        self.assertAlmostEqual((1 + 6.6) / 2, 3.8)
        self.assertEqual(steps[1][1], [1.5, 7.75])
        self.assertAlmostEqual(steps[1][2], 21.25)
        self.assertAlmostEqual((1.5 + 7.75) / 2, 4.625)
        self.assertAlmostEqual(steps[2][1][0], 7 / 3)
        self.assertAlmostEqual(steps[2][1][1], 9.0)
        self.assertAlmostEqual(steps[2][2], 20 / 3)
        self.assertEqual(steps[3][0], steps[2][0])
        self.assertAlmostEqual((7 / 3 + 9) / 2, 5.6667, places=4)

    def test_init_table(self):
        from aiguide import unsupervised as U
        r = U.init_experiment()
        want = {"random": (1.669, 37.5, 5.16, 0.862), "k-means++": (1.330, 54.0, 2.79, 0.905)}
        for init, (ratio, near, worst, a) in want.items():
            self.assertAlmostEqual(r[init]["ratio"], ratio, delta=HALF)
            self.assertAlmostEqual(100 * r[init]["near_opt"], near, delta=0.051)
            self.assertAlmostEqual(r[init]["worst"], worst, delta=0.0051)
            self.assertAlmostEqual(r[init]["ari"], a, delta=HALF)
        # ten restarts, keeping the best run
        self.assertAlmostEqual(100 * (1 - 0.46 ** 10), 99.96, delta=0.0051)
        self.assertAlmostEqual(100 * (1 - 0.625 ** 10), 99.09, delta=0.0051)
        # bound of Arthur and Vassilvitskii for k = 8
        self.assertAlmostEqual(8 * (math.log(8) + 2), 32.6, delta=0.05)

    def test_exercise_c1(self):
        from aiguide import unsupervised as U
        steps = U.lloyd_example((0, 1, 3, 10, 12), (0, 3))
        self.assertEqual(len(steps), 3)
        self.assertAlmostEqual(steps[0][1][1], 25 / 3)
        self.assertEqual(steps[1][1], [4 / 3, 11.0])
        self.assertAlmostEqual(steps[2][2], 20 / 3)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestHierarchicalAndDensity(unittest.TestCase):
    def test_single_and_complete_worked_example(self):
        from scipy.cluster.hierarchy import linkage
        from aiguide import unsupervised as U
        Z = U.single_linkage_example()
        self.assertEqual(Z[:, 2].tolist(), [1.0, 1.5, 2.0, 4.0])
        self.assertEqual(Z[:, 3].tolist(), [2, 2, 3, 5])
        Zc = linkage(np.array([[0.0], [1.0], [3.0], [7.0], [8.5]]), method="complete")
        self.assertEqual(Zc[:, 2].tolist(), [1.0, 1.5, 3.0, 8.5])

    def test_linkage_table(self):
        from aiguide import unsupervised as U
        r = U.linkage_experiment()
        want = {"single": 0.000, "complete": 0.944, "average": 0.975, "ward": 0.975}
        for m, v in want.items():
            self.assertEqual(r[m]["separated"], 1.0)
            self.assertAlmostEqual(r[m]["bridged"], v, delta=HALF)
        # memory of a full distance matrix for n = 100 000 points (float64)
        n = 100_000
        self.assertAlmostEqual(n * (n - 1) / 2 * 8 / 1e9, 40.0, delta=0.01)

    def test_dbscan(self):
        from aiguide import unsupervised as U
        r = U.dbscan_experiment()
        self.assertAlmostEqual(r["moons"]["kmeans"], 0.249, delta=HALF)
        self.assertAlmostEqual(r["rings"]["kmeans"], -0.001, delta=HALF)
        self.assertEqual(r["moons"]["dbscan"], 1.0)
        self.assertEqual(r["rings"]["dbscan"], 1.0)
        want = [(0.05, 0.026, 36, 36.0), (0.1, 0.997, 2, 0.2), (0.15, 1.0, 2, 0.0), (0.3, 1.0, 2, 0.0), (0.4, 0.0, 1, 0.0)]
        for (eps, a, k, noise), (e2, a2, k2, n2) in zip(r["sweep"], want):
            self.assertEqual(eps, e2)
            self.assertAlmostEqual(a, a2, delta=HALF)
            self.assertEqual(k, k2)
            self.assertAlmostEqual(100 * noise, n2, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestEvaluation(unittest.TestCase):
    def test_silhouette_worked_example(self):
        from sklearn.metrics import silhouette_samples
        x = np.array([1.0, 2, 4, 8, 9, 10])[:, None]
        s = silhouette_samples(x, [0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(s[0], 0.75)
        self.assertAlmostEqual(s[2], 0.5)
        self.assertAlmostEqual((5 - 2.5) / 5, 0.5)
        self.assertAlmostEqual((8 - 2) / 8, 0.75)
        self.assertAlmostEqual(s.mean(), 0.738, delta=HALF)

    def test_silhouette_experiment_and_figure(self):
        from aiguide import unsupervised as U
        r = U.silhouette_experiment()
        curve = U.silhouette_curve()
        self.assertEqual(max(curve, key=lambda p: p[1])[0], 4)
        self.assertEqual(dict(curve)[4], 0.741)
        for pts in figure_points("silhouette:k").values():
            self.assertEqual(pts, [(float(k), v) for k, v in curve])
        self.assertAlmostEqual(r["rings_true"], 0.160, delta=HALF)
        self.assertAlmostEqual(r["rings_kmeans"], 0.328, delta=HALF)
        self.assertAlmostEqual(r["rings_kmeans_ari"], -0.001, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestPCA(unittest.TestCase):
    def test_covariance_worked_example(self):
        from aiguide import unsupervised as U
        r = U.covariance_example()
        self.assertAlmostEqual(r["eigenvalues"][0], 5.561553, places=6)
        self.assertAlmostEqual(r["eigenvalues"][1], 1.438447, places=6)
        self.assertAlmostEqual(r["v1"][0], 0.7882, places=4)
        self.assertAlmostEqual(r["v1"][1], 0.6154, places=4)
        self.assertAlmostEqual((5.561553 - 4) / 2, 0.7808, places=4)
        self.assertAlmostEqual(r["ratio"], 0.7945, places=4)
        self.assertAlmostEqual(1.438447 / 7, 0.2055, places=4)

    def test_pca_matches_eigendecomposition(self):
        from aiguide import unsupervised as U
        rng = np.random.default_rng(0)
        X = rng.multivariate_normal([0, 0], [[4, 2], [2, 3]], 20000)
        W, var, Z = U.pca(X, 2)
        w, V = np.linalg.eigh(np.cov(X.T))
        self.assertTrue(np.allclose(var[:2], w[::-1]))
        self.assertTrue(np.allclose(np.abs(W[0]), np.abs(V[:, 1])))
        self.assertTrue(np.allclose(Z.var(0, ddof=1), var[:2]))
        self.assertTrue(np.allclose(var[:2], [5.56, 1.44], atol=0.1))

    def test_spiked(self):
        from aiguide import unsupervised as U
        r = U.spiked_experiment()
        for got, want in zip(r["top"], (10.81, 5.79, 3.17, 1.47, 1.39)):
            self.assertAlmostEqual(got, want, delta=0.0051)
        self.assertAlmostEqual(r["explained3"], 0.297, delta=HALF)
        self.assertAlmostEqual(r["population_explained3"], 20 / 67)
        self.assertAlmostEqual(20 / 67, 0.299, delta=HALF)
        for got, want in zip(r["angles"], (3.5, 7.0, 10.0)):
            self.assertAlmostEqual(got, want, delta=0.051)
        self.assertAlmostEqual(r["tail_mean"], 1.00, delta=0.0051)
        pts = U.scree_points()
        self.assertEqual([v for _, v in pts[:5]], [10.81, 5.79, 3.17, 1.47, 1.39])
        for got in figure_points("scree:sample").values():
            self.assertEqual(got, [(float(i), v) for i, v in pts])

    def test_scaling(self):
        from aiguide import unsupervised as U
        r = U.scaling_experiment()
        self.assertGreater(r["raw_ratio"], 0.99999)
        self.assertAlmostEqual(100 * r["raw_ratio"], 99.9998, delta=0.00005)
        self.assertGreater(r["raw_pc1"][1], 0.99999)
        self.assertAlmostEqual(r["std_ratio"], 0.513, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestTSNE(unittest.TestCase):
    def test_sizes_and_distances_not_preserved(self):
        from aiguide import unsupervised as U
        r = U.tsne_experiment()
        self.assertAlmostEqual(r["original"]["spread_B_over_A"], 10.1, delta=0.051)
        self.assertAlmostEqual(r["original"]["dist_AC_over_AB"], 10.0, delta=0.051)
        self.assertAlmostEqual(r["tsne"]["spread_B_over_A"], 1.1, delta=0.051)
        self.assertAlmostEqual(r["tsne"]["dist_AC_over_AB"], 1.2, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestAnomaly(unittest.TestCase):
    def test_mahalanobis_worked_example(self):
        from aiguide import unsupervised as U
        S = np.array([[4.0, 2.0], [2.0, 3.0]])
        self.assertTrue(np.allclose(np.linalg.inv(S), np.array([[3, -2], [-2, 4]]) / 8))
        d = U.mahalanobis_scores(np.array([[3.0, -3.0], [3.0, 3.0]]), np.zeros(2), S)
        self.assertAlmostEqual(d[0], 12.375)
        self.assertAlmostEqual(d[1], 3.375)
        self.assertAlmostEqual(3 * 9 + 2 * 2 * 9 + 4 * 9, 99)
        self.assertAlmostEqual(3 * 9 - 2 * 2 * 9 + 4 * 9, 27)
        self.assertAlmostEqual(U.chi2_threshold(), 9.210, delta=HALF)
        self.assertAlmostEqual(-2 * math.log(0.01), U.chi2_threshold())

    def test_exercise_c3(self):
        from aiguide import unsupervised as U
        S = np.array([[4.0, 2.0], [2.0, 3.0]])
        d = U.mahalanobis_scores(np.array([[4.0, 0.0], [0.0, 4.0]]), np.zeros(2), S)
        self.assertAlmostEqual(d[0], 6.0)
        self.assertAlmostEqual(d[1], 8.0)

    def test_table(self):
        from aiguide import unsupervised as U
        r = U.anomaly_experiment()
        want = {"mahalanobis": (1.0, 0.009), "kmeans_distance": (1.0, 1.0), "isolation_forest": (1.0, 0.980),
                "one_class_svm": (1.0, 0.745)}
        for name, (g, loc) in want.items():
            self.assertAlmostEqual(r[name]["global"], g, delta=HALF)
            self.assertAlmostEqual(r[name]["local"], loc, delta=HALF)

    def test_isolation_constant(self):
        # c(n) = 2 H(n - 1) - 2 (n - 1) / n, with H the harmonic number; n = 256 is the default subsample size
        n = 256
        H = sum(1 / i for i in range(1, n))
        self.assertAlmostEqual(2 * H - 2 * (n - 1) / n, 10.25, delta=0.0051)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestSegmentation(unittest.TestCase):
    def test_table(self):
        from aiguide import unsupervised as U
        r = U.segmentation_experiment()
        want = [(2, 0.241, 0.184, 0.998), (3, 0.242, 0.194, 0.651), (4, 0.251, 0.204, 0.732), (5, 0.269, 0.222, 0.617),
                (6, 0.249, 0.207, 0.710)]
        for (k, s, sp, st), (k2, s2, sp2, st2) in zip(r["rows"], want):
            self.assertEqual(k, k2)
            self.assertAlmostEqual(s, s2, delta=HALF)
            self.assertAlmostEqual(sp, sp2, delta=HALF)
            self.assertAlmostEqual(st, st2, delta=HALF)
        self.assertAlmostEqual(r["overall_churn"], 0.180, delta=HALF)
        want_churn = [(32.7, 681), (23.4, 543), (17.8, 2083), (10.6, 1693)]
        for (c, n), (c2, n2) in zip(r["churn_k4"], want_churn):
            self.assertAlmostEqual(100 * c, c2, delta=0.051)
            self.assertEqual(n, n2)
        self.assertEqual(sum(n for _, n in want_churn), 5000)
        self.assertAlmostEqual(32.7 / 10.6, 3.1, delta=0.05)


if __name__ == "__main__":
    unittest.main()
