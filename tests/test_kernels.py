"""Reproduce every number printed in the chapter "Distance-Based and Kernel Methods" (numpy and scikit-learn in
code/.venv). Two Gaussian classes have a closed-form Bayes error, the noisy XOR problem has Bayes error 0.10, the
hard-margin example is solved by hand; seeds are fixed."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import kernels as K_raw
    from aiguide.memo import memo_module
    K = memo_module(K_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF = 0.00051
CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/machine-learning/kernel-instance"


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestNearestNeighbors(unittest.TestCase):
    def test_knn_and_cover_hart(self):
        r = K.knn_experiment()
        want = {1: 0.225, 5: 0.180, 15: 0.167, 51: 0.162, 151: 0.161}
        for k, v in want.items():
            self.assertAlmostEqual(r["rows"][k], v, delta=HALF, msg=k)
        self.assertAlmostEqual(r["bayes"], 0.1587, delta=0.00005)
        self.assertAlmostEqual(r["asym_1nn"], 0.2248, delta=0.00005)
        self.assertAlmostEqual(r["bound"], 0.2670, delta=0.00005)
        self.assertAlmostEqual(r["big_1nn"], 0.223, delta=HALF)
        self.assertLess(r["bayes"], r["asym_1nn"])
        self.assertLess(r["asym_1nn"], r["bound"])

    def test_normalization_example(self):
        q, a, b = np.array([30.0, 20.0]), np.array([32.0, 50.0]), np.array([45.0, 21.0])
        self.assertAlmostEqual(np.linalg.norm(a - q), 30.07, delta=0.0051)
        self.assertAlmostEqual(np.linalg.norm(b - q), 15.03, delta=0.0051)
        sd = np.array([10.0, 50.0])
        self.assertAlmostEqual(np.linalg.norm((a - q) / sd), 0.632, delta=HALF)
        self.assertAlmostEqual(np.linalg.norm((b - q) / sd), 1.500, delta=HALF)
        self.assertEqual(((a - q) / sd).tolist(), [0.2, 0.6])
        self.assertEqual(((b - q) / sd).tolist(), [1.5, 0.02])

    def test_scaling(self):
        r = K.scaling_experiment()
        self.assertAlmostEqual(r["raw"], 0.502, delta=HALF)
        self.assertAlmostEqual(r["standardized"], 0.166, delta=HALF)

    def test_curse_of_dimensionality(self):
        for d, e in {1: 0.1, 2: 0.316, 10: 0.794, 100: 0.977, 1000: 0.998}.items():
            self.assertAlmostEqual(K_raw.edge_for_fraction(0.1, d), e, delta=HALF)
        c = K.distance_contrast()
        for d, v, tol in ((2, 82.1, 0.051), (10, 2.73, 0.0051), (100, 0.442, HALF), (1000, 0.118, HALF)):
            self.assertAlmostEqual(c[d], v, delta=tol, msg=d)
        n = K.noise_dims_experiment()
        for m, v in {0: 0.166, 10: 0.186, 100: 0.272}.items():
            self.assertAlmostEqual(n[m], v, delta=HALF, msg=m)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestSVM(unittest.TestCase):
    def test_hard_margin_by_hand(self):
        h = K_raw.hard_margin_example()
        np.testing.assert_allclose(h["w"], [1.0, 0.0], atol=1e-3)
        self.assertAlmostEqual(h["b"], -2.0, delta=1e-3)
        self.assertEqual(h["support"], [0, 3, 4])
        np.testing.assert_allclose(h["alpha"], [0.5, 0, 0, 0.25, 0.25, 0], atol=1e-3)
        self.assertAlmostEqual(h["margin"], 2.0, delta=1e-3)
        # hand solution: w = sum alpha_i y_i x_i, sum alpha_i y_i = 0, |w|^2 = sum alpha_i
        a = np.array([0.5, 0, 0, 0.25, 0.25, 0])
        np.testing.assert_allclose((a * K_raw.HARD_Y) @ K_raw.HARD_X, [1.0, 0.0])
        self.assertEqual(float((a * K_raw.HARD_Y).sum()), 0.0)
        self.assertEqual(float(a.sum()), 1.0)
        m = K_raw.HARD_Y * (K_raw.HARD_X @ np.array([1.0, 0.0]) - 2.0)
        self.assertEqual(m.tolist(), [1.0, 2.0, 2.0, 1.0, 1.0, 2.0])

    def test_soft_margin(self):
        r = K.soft_margin_experiment()
        want = {0.001: (358, 7.41, 0.390, 0.423), 0.01: (245, 2.45, 0.150, 0.170), 0.1: (176, 1.60, 0.163, 0.167),
                1.0: (161, 1.49, 0.163, 0.166), 10.0: (159, 1.44, 0.163, 0.166)}
        for row in r["rows"]:
            sv, mg, tr, te = want[row["C"]]
            self.assertEqual(row["n_sv"], sv)
            self.assertAlmostEqual(row["margin"], mg, delta=0.0051)
            self.assertAlmostEqual(row["train"], tr, delta=HALF)
            self.assertAlmostEqual(row["test"], te, delta=HALF)
        self.assertAlmostEqual(r["obj_sklearn"], 16.620, delta=HALF)
        self.assertLess(abs(r["obj_sub"] - r["obj_sklearn"]) / r["obj_sklearn"], 1e-5)
        self.assertAlmostEqual(r["test_sub"], 0.167, delta=HALF)

    def test_hinge_vs_logistic(self):
        r = K.hinge_vs_logistic()
        want = [(-1, 2, 1.3133), (0, 1, 0.6931), (1, 0, 0.3133), (2, 0, 0.1269)]
        for (z, h, l), (z2, h2, l2) in zip(r["losses"], want):
            self.assertEqual((z, h), (z2, h2))
            self.assertAlmostEqual(l, l2, delta=0.00005)
        self.assertAlmostEqual(r["svm"], 0.166, delta=HALF)
        self.assertAlmostEqual(r["logreg"], 0.167, delta=HALF)
        self.assertAlmostEqual(r["agree"], 0.993, delta=HALF)
        self.assertAlmostEqual(r["angle_deg"], 1.3, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestKernels(unittest.TestCase):
    def test_kernel_example(self):
        e = K_raw.kernel_example()
        self.assertEqual((e["dot"], e["poly"], e["sqdist"]), (5.0, 36.0, 5.0))
        self.assertAlmostEqual(e["explicit"], 36.0, places=10)
        self.assertAlmostEqual(e["rbf"], 0.0821, delta=0.00005)
        # the six products of the explicit map: 1 + 6 + 4 + 9 + 4 + 12
        px, pz = K_raw.phi_poly2([1.0, 2.0]), K_raw.phi_poly2([3.0, 1.0])
        np.testing.assert_allclose(px * pz, [1, 6, 4, 9, 4, 12])

    def test_xor(self):
        r = K.xor_experiment()
        want = {"linear": (0.489, None, 963), "poly2": (0.155, None, 535), "rbf0.1": (0.208, None, 780),
                "rbf1": (0.135, None, 478), "rbf10": (0.120, None, 392), "rbf100": (0.123, 0.110, 612),
                "rbf1000": (0.212, 0.021, 956)}
        for k, (te, tr, sv) in want.items():
            self.assertAlmostEqual(r[k]["test"], te, delta=HALF, msg=k)
            if tr is not None:
                self.assertAlmostEqual(r[k]["train"], tr, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["n_sv"], sv, delta=0.51, msg=k)

    def test_figure(self):
        pts = K_raw.xor_points()
        for k in ("test", "train"):
            for got in figure_points(f"xor:{k}").values():
                self.assertEqual(got, pts[k])

    def test_hard_margin_figure(self):
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            block = re.search(r"% hard:points\n(.*?)% end", text, re.S).group(1)
            pts = sorted(tuple(map(float, p.split(","))) for p in re.findall(r"\(\s*(-?[0-9.]+\s*,\s*-?[0-9.]+)\s*\)", block))
            self.assertEqual(pts, sorted(map(tuple, K_raw.HARD_X.tolist())), lang)

    def test_random_features_and_memory(self):
        r = K.rff_experiment()
        for D, v, tol in ((10, 0.226, HALF), (100, 0.0859, 0.00005), (1000, 0.0251, 0.00005), (10000, 0.00786, 0.000005)):
            self.assertAlmostEqual(r["err"][D], v, delta=tol, msg=D)
        self.assertAlmostEqual(r["test"][100], 0.124, delta=HALF)
        self.assertAlmostEqual(r["test"][1000], 0.119, delta=HALF)
        self.assertAlmostEqual(K_raw.gram_memory_gib(10 ** 4), 0.745, delta=HALF)
        self.assertAlmostEqual(K_raw.gram_memory_gib(10 ** 5), 74.5, delta=0.051)


if __name__ == "__main__":
    unittest.main()
