"""Reproduce every number printed in the chapter "Linear Algebra"."""
import math
import unittest
from pathlib import Path

from aiguide import linear_algebra as la

VOCAB = ["model", "data", "price", "discount", "customer"]
DOCS = ["price discount customer", "price discount price discount customer customer", "model data data"]
RATINGS = [[5, 5, 1, 1], [4, 5, 1, 2], [1, 1, 5, 4], [2, 1, 4, 5], [5, 4, 2, 1]]
X_ORDERS = [[1, 1], [1, 2], [1, 3], [1, 4]]
Y_ORDERS = [2, 3, 5, 6]


class TestVectors(unittest.TestCase):
    def test_combination_and_independence(self):
        u, v = [1, 2], [3, 4]
        self.assertEqual(1 * 4 - 3 * 2, -2)                       # det != 0: independent
        self.assertEqual([-1 * a + 2 * b for a, b in zip(u, v)], [5, 6])
        self.assertEqual(1 * 4 - 2 * 2, 0)                        # (1, 2), (2, 4): dependent

    def test_dot_norms_cosine(self):
        u, v = [3, 4], [4, 3]
        self.assertEqual(la.dot(u, v), 24)
        self.assertEqual(la.norm(u), 5)
        self.assertAlmostEqual(la.cosine(u, v), 0.96)
        self.assertAlmostEqual(math.degrees(math.acos(0.96)), 16.26, places=2)
        self.assertEqual(la.norm(u, 1), 7)
        self.assertEqual(la.norm(u, math.inf), 4)

    def test_documents(self):
        vecs = [la.count_vector(d, VOCAB) for d in DOCS]
        self.assertEqual(vecs, [[0, 0, 1, 1, 1], [0, 0, 2, 2, 2], [1, 2, 0, 0, 0]])
        self.assertAlmostEqual(la.cosine(vecs[0], vecs[1]), 1.0)
        self.assertEqual(la.cosine(vecs[0], vecs[2]), 0.0)
        dist = lambda a, b: la.norm([x - y for x, y in zip(a, b)])
        self.assertAlmostEqual(dist(vecs[0], vecs[1]), 1.732051, places=6)
        self.assertAlmostEqual(dist(vecs[0], vecs[2]), 2.828427, places=6)
        self.assertAlmostEqual(dist(vecs[1], vecs[2]), 4.123106, places=6)


class TestMatrices(unittest.TestCase):
    def test_transformations_do_not_commute(self):
        rot, scale = [[0, -1], [1, 0]], [[2, 0], [0, 0.5]]
        self.assertEqual(la.matmul(rot, scale), [[0, -0.5], [2, 0]])
        self.assertEqual(la.matmul(scale, rot), [[0, -2], [0.5, 0]])
        self.assertEqual(la.matmul(rot, [[1], [0]]), [[0], [1]])

    def test_four_views(self):
        a, b = [[1, 2], [3, 4]], [[5, 6], [7, 8]]
        want = [[19, 22], [43, 50]]
        self.assertEqual(la.matmul(a, b), want)
        self.assertEqual(la.matmul_columns(a, b), want)
        self.assertEqual(la.matmul_outer(a, b), want)
        self.assertEqual(la.matmul(b, a), [[23, 34], [31, 46]])
        self.assertEqual([[5 + 14, 6 + 16], [15 + 28, 18 + 32]], want)   # outer-product sum

    def test_inverse(self):
        m = [[4, 10], [10, 30]]
        inv = la.inverse_2x2(m)
        self.assertEqual(inv, [[1.5, -0.5], [-0.5, 0.2]])
        self.assertEqual(la.matmul(m, inv), [[1, 0], [0, 1]])
        self.assertEqual(4 * 30 - 10 * 10, 20)

    def test_rank_and_null_space(self):
        x = [[1, 1, 2], [1, 2, 4], [1, 3, 6]]
        self.assertEqual(la.rank(x), 2)
        self.assertEqual(la.matmul(x, [[0], [2], [-1]]), [[0], [0], [0]])
        self.assertEqual(la.rank([[1, 1], [1, 2], [1, 3]]), 2)


class TestLeastSquares(unittest.TestCase):
    def test_projection(self):
        c = la.least_squares(X_ORDERS, Y_ORDERS)
        self.assertAlmostEqual(c[0], 0.5)
        self.assertAlmostEqual(c[1], 1.4)
        fitted = [0.5 + 1.4 * x for x in (1, 2, 3, 4)]
        resid = [y - f for y, f in zip(Y_ORDERS, fitted)]
        for got, want in zip(fitted, [1.9, 3.3, 4.7, 6.1]):
            self.assertAlmostEqual(got, want)
        for got, want in zip(resid, [0.1, -0.3, 0.3, -0.1]):
            self.assertAlmostEqual(got, want)
        for col in la.transpose(X_ORDERS):
            self.assertAlmostEqual(la.dot(col, resid), 0)
        self.assertAlmostEqual(0.1 - 0.6 + 0.9 - 0.4, 0)
        self.assertEqual(la.dot(Y_ORDERS, Y_ORDERS), 74)
        self.assertAlmostEqual(la.dot(fitted, fitted), 73.8)
        self.assertAlmostEqual(la.dot(resid, resid), 0.2)

    def test_conditioning(self):
        a = [[1, 1], [1, 1.0001]]
        x1, x2 = la.solve(a, [2, 2.0001]), la.solve(a, [2, 2.0002])
        for got, want in zip(x1, [1, 1]):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(x2, [0, 2]):
            self.assertAlmostEqual(got, want, places=9)
        lam, _ = la.jacobi_eigen(a)
        self.assertAlmostEqual(lam[0], 2.00005, places=5)
        self.assertAlmostEqual(lam[1] / 1e-5, 4.99988, places=4)
        kappa = lam[0] / lam[1]
        self.assertAlmostEqual(kappa, 40002, delta=0.01)
        self.assertAlmostEqual(kappa ** 2 / 1e9, 1.6, places=3)
        self.assertAlmostEqual(0.0001 / math.hypot(2, 2.0001) * 100, 0.0035, places=4)   # percent
        self.assertAlmostEqual(math.log10(kappa ** 2), 9.2, places=1)                     # digits lost


class TestEigen(unittest.TestCase):
    def test_symmetric_two_by_two(self):
        lam, vec = la.jacobi_eigen([[2, 1], [1, 2]])
        self.assertAlmostEqual(lam[0], 3)
        self.assertAlmostEqual(lam[1], 1)
        self.assertAlmostEqual(abs(vec[0][0]), 1 / math.sqrt(2))
        self.assertAlmostEqual(vec[0][0] * vec[1][0] + vec[0][1] * vec[1][1], 0)

    def test_power_iteration(self):
        xs = la.power_iteration([[2, 1], [1, 2]], [1, 0], 6)
        angles = [math.degrees(math.atan2(x[1], x[0])) for x in xs]
        for got, want in zip(angles, [0, 26.5651, 38.6598, 42.8789, 44.2927, 44.7642, 44.9214]):
            self.assertAlmostEqual(got, want, places=4)
        gaps = [45 - a for a in angles]
        self.assertAlmostEqual(gaps[2] / gaps[1], 0.344, places=3)
        self.assertAlmostEqual(gaps[6] / gaps[5], 0.3333, places=4)
        self.assertAlmostEqual(xs[1][0], 0.894427, places=6)
        self.assertAlmostEqual(xs[1][1], 0.447214, places=6)

    def test_covariance_and_definiteness(self):
        lam, _ = la.jacobi_eigen([[4, 2], [2, 3]])
        self.assertAlmostEqual(lam[0], (7 + math.sqrt(17)) / 2)
        self.assertAlmostEqual(lam[0], 5.561553, places=6)
        self.assertAlmostEqual(lam[1], 1.438447, places=6)
        self.assertEqual(4 * 3 - 2 * 2, 8)
        # Variance along a = (1, 1)/sqrt(2): a^T S a.
        self.assertAlmostEqual((4 + 2 + 2 + 3) / 2, 5.5)
        lam, _ = la.jacobi_eigen([[2, 3], [3, 4]])
        self.assertLess(lam[1], 0)


class TestSVD(unittest.TestCase):
    def test_small_svd(self):
        us, sig, vs = la.svd([[3, 0], [4, 5]])
        self.assertAlmostEqual(sig[0], math.sqrt(45))
        self.assertAlmostEqual(sig[1], math.sqrt(5))
        self.assertAlmostEqual(sig[0], 6.708204, places=6)
        self.assertAlmostEqual(sig[1], 2.236068, places=6)
        self.assertEqual(la.matmul(la.transpose([[3, 0], [4, 5]]), [[3, 0], [4, 5]]), [[25, 20], [20, 25]])
        self.assertAlmostEqual(9 + 16 + 25, 45 + 5)
        self.assertAlmostEqual(abs(us[0][0]), 1 / math.sqrt(10))
        self.assertAlmostEqual(abs(us[0][1]), 3 / math.sqrt(10))

    def test_figure_arrows(self):
        # sigma_1 u_1 = (3, 9)/sqrt(2) / 3 ... written in the figure as rounded coordinates.
        s1u1 = [math.sqrt(45) * x for x in (1 / math.sqrt(10), 3 / math.sqrt(10))]
        s2u2 = [math.sqrt(5) * x for x in (3 / math.sqrt(10), -1 / math.sqrt(10))]
        chapter = Path(__file__).resolve().parents[2] / "book/parts/mathematics/linear-algebra"
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for p in (s1u1, s2u2, [1 / math.sqrt(2), 1 / math.sqrt(2)], [1 / math.sqrt(2), -1 / math.sqrt(2)]):
                self.assertIn(f"(axis cs:{p[0]:.4f},{p[1]:.4f})", text, lang)

    def test_ratings(self):
        us, sig, vs = la.svd(RATINGS)
        for got, want in zip(sig, [13.3616, 7.1565, 1.4973, 1.0051]):
            self.assertAlmostEqual(got, want, places=4)
        energy = [s * s for s in sig]
        self.assertAlmostEqual(sum(energy), la.frobenius(RATINGS) ** 2)
        self.assertEqual(sum(x * x for row in RATINGS for x in row), 233)
        self.assertAlmostEqual(energy[0] / 233, 0.7662, places=4)
        self.assertAlmostEqual((energy[0] + energy[1]) / 233, 0.9860, places=4)
        for k, want in ((1, 7.3802), (2, 1.8034)):
            approx = la.low_rank(RATINGS, k)
            err = la.frobenius([[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(RATINGS, approx)])
            self.assertAlmostEqual(err, want, places=4)
            self.assertAlmostEqual(err ** 2, sum(energy[k:]), places=9)        # Eckart-Young
        r2 = la.low_rank(RATINGS, 2)
        self.assertLess(max(abs(a - b) for r, s in zip(RATINGS, r2) for a, b in zip(r, s)), 0.6)
        self.assertEqual(50 * (1_000_000 + 10_000), 50_500_000)
        self.assertEqual([round(x, 2) for x in r2[0]], [4.98, 5.01, 0.98, 1.02])
        self.assertEqual([round(x, 2) for x in r2[2]], [1.25, 0.75, 4.5, 4.47])
        # The first two right singular vectors separate the action and romance items.
        self.assertEqual([round(x, 2) for x in vs[1]] if vs[1][2] > 0 else [round(-x, 2) for x in vs[1]],
                         [-0.36, -0.44, 0.59, 0.58])


class TestTensors(unittest.TestCase):
    def test_einsum(self):
        a, b = [[1, 2], [3, 4]], [[5, 6], [7, 8]]
        self.assertEqual(la.einsum("ij,jk->ik", a, b), [[19, 22], [43, 50]])
        self.assertEqual(la.einsum("i,i->", [1, 2, 3], [4, 5, 6]), 32)
        self.assertEqual(la.einsum("ij,j->i", a, [1, 1]), [3, 7])
        q = [[[1, 0], [0, 1], [1, 1]]]                        # batch 1, 3 tokens, d = 2
        k = [[[1, 0], [0, 1], [1, 1]]]
        self.assertEqual(la.einsum("bqd,bkd->bqk", q, k), [[[1, 0, 1], [0, 1, 1], [1, 1, 2]]])

    def test_attention_shapes(self):
        b, t, d = 2, 3, 4
        self.assertEqual(b * t * t, 18)
        self.assertEqual(2048 ** 2 * 4 / 2 ** 20, 16.0)       # one float32 T x T score matrix, MB


class TestAgainstNumpy(unittest.TestCase):
    def test_against_numpy(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed; run `make venv`")
        r = np.array(RATINGS, dtype=float)
        self.assertTrue(np.allclose(np.linalg.svd(r, compute_uv=False), la.svd(RATINGS)[1]))
        self.assertEqual(np.linalg.matrix_rank(np.array([[1, 1, 2], [1, 2, 4], [1, 3, 6]])), 2)
        self.assertTrue(np.allclose(np.linalg.eigvalsh([[4, 2], [2, 3]]), sorted(la.jacobi_eigen([[4, 2], [2, 3]])[0])))
        self.assertTrue(np.allclose(np.linalg.lstsq(np.array(X_ORDERS, float), np.array(Y_ORDERS, float), rcond=None)[0],
                                    la.least_squares(X_ORDERS, Y_ORDERS)))
        self.assertAlmostEqual(np.linalg.cond(np.array([[1, 1], [1, 1.0001]])), 40002, delta=0.01)
        q = np.arange(24, dtype=float).reshape(2, 3, 4)
        self.assertTrue(np.allclose(np.einsum("bqd,bkd->bqk", q, q), la.einsum("bqd,bkd->bqk", q.tolist(), q.tolist())))
