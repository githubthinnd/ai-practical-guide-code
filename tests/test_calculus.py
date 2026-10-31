"""Reproduce every number printed in the chapter "Calculus, Automatic Differentiation and
Optimization"."""
import math
import re
import unittest
from pathlib import Path

from aiguide import calculus as c

FIGURE_STEPS = list(range(0, 61, 5))
FIGURE_ETAS = {"a": 0.05, "b": 0.1, "c": 2 / 11, "d": 0.21}
NONCONVEX_DF = staticmethod(lambda x: 4 * x ** 3 - 6 * x + 1)


class TestDerivative(unittest.TestCase):
    def test_linear_approximation_of_cube(self):
        rows = {0.1: (9.261, 9.2, 0.061, 6.1), 0.01: (8.120601, 8.12, 0.000601, 6.01),
                0.001: (8.012006001, 8.012, 0.000006001, 6.001)}
        for h, (exact, approx, err, ratio) in rows.items():
            self.assertAlmostEqual((2 + h) ** 3, exact, places=9)
            self.assertAlmostEqual(8 + 12 * h, approx, places=12)
            self.assertAlmostEqual((2 + h) ** 3 - (8 + 12 * h), err, places=9)
            self.assertAlmostEqual(((2 + h) ** 3 - (8 + 12 * h)) / h ** 2, ratio, places=6)
        # The error is exactly 6h^2 + h^3.
        self.assertAlmostEqual(6 * 0.01 + 0.001, 0.061)


class TestGradientHessian(unittest.TestCase):
    def test_quadratic_in_two_variables(self):
        x, y = 1, 2
        self.assertEqual((2 * x + 3 * y, 3 * x + 4 * y), (8, 11))
        self.assertAlmostEqual(3 + math.sqrt(10), 6.162278, places=6)
        self.assertAlmostEqual(3 - math.sqrt(10), -0.162278, places=6)
        self.assertEqual(2 * 4 - 3 * 3, -1)           # det H < 0: a saddle
        # Directional derivative along (1, 1)/sqrt(2).
        self.assertAlmostEqual((8 + 11) / math.sqrt(2), 13.435029, places=6)

    def test_least_squares_gradient(self):
        # f(x) = ||Ax - b||^2 with A = [[1, 2], [3, 4]], b = (1, 1), x = (1, 0).
        a, b, x = [[1, 2], [3, 4]], [1, 1], [1, 0]
        r = [sum(a[i][j] * x[j] for j in range(2)) - b[i] for i in range(2)]
        self.assertEqual(r, [0, 2])
        grad = [2 * sum(a[i][j] * r[i] for i in range(2)) for j in range(2)]
        self.assertEqual(grad, [12, 16])
        f = lambda v: sum((sum(a[i][j] * v[j] for j in range(2)) - b[i]) ** 2 for i in range(2))
        h = 1e-6
        for j in range(2):
            e = [h if k == j else 0 for k in range(2)]
            num = (f([x[k] + e[k] for k in range(2)]) - f([x[k] - e[k] for k in range(2)])) / (2 * h)
            self.assertAlmostEqual(num, grad[j], places=6)


class TestAutodiff(unittest.TestCase):
    def test_forward_values(self):
        z = 0.5 * 2 - 0.5
        s = 1 / (1 + math.exp(-z))
        self.assertAlmostEqual(z, 0.5)
        self.assertAlmostEqual(s, 0.622459, places=6)
        self.assertAlmostEqual(s - 1, -0.377541, places=6)
        self.assertAlmostEqual((s - 1) ** 2, 0.142537, places=6)
        self.assertAlmostEqual(2 * (s - 1), -0.755081, places=6)
        self.assertAlmostEqual(s * (1 - s), 0.235004, places=6)
        self.assertAlmostEqual(2 * (s - 1) * s * (1 - s), -0.177447, places=6)
        # Self-consistency of the printed, rounded intermediates.
        self.assertAlmostEqual(-0.755081 * 0.235004, -0.177447, places=6)
        self.assertAlmostEqual(-0.177447 * 2, -0.354894, places=6)

    def test_reverse_mode(self):
        w, b = c.Value(0.5), c.Value(-0.5)
        loss = c.neuron_loss(w, b, 2.0, 1.0)
        loss.backward()
        self.assertAlmostEqual(loss.data, 0.142537, places=6)
        self.assertAlmostEqual(w.grad, -0.354894, places=6)
        self.assertAlmostEqual(b.grad, -0.177447, places=6)

    def test_forward_mode_needs_one_pass_per_input(self):
        dw = c.neuron_loss(c.Dual(0.5, 1), c.Dual(-0.5, 0), 2.0, 1.0).dot
        db = c.neuron_loss(c.Dual(0.5, 0), c.Dual(-0.5, 1), 2.0, 1.0).dot
        w, b = c.Value(0.5), c.Value(-0.5)
        c.neuron_loss(w, b, 2.0, 1.0).backward()
        self.assertAlmostEqual(dw, w.grad, places=12)
        self.assertAlmostEqual(db, b.grad, places=12)

    def test_shared_node_accumulates(self):
        # f(x) = x * x uses x twice: the two contributions must add up to 2x.
        x = c.Value(3.0)
        (x * x).backward()
        self.assertEqual(x.grad, 6.0)


class TestFiniteDifferences(unittest.TestCase):
    def test_error_table(self):
        rows = {r[0]: r[1:] for r in c.finite_difference_errors(
            math.exp, math.exp, 1.0, [10 ** -k for k in range(1, 11)])}
        self.assertAlmostEqual(rows[1e-1][0], 1.41e-1, delta=0.005e-1)
        self.assertAlmostEqual(rows[1e-1][1], 4.53e-3, delta=0.005e-3)
        self.assertAlmostEqual(rows[1e-3][0], 1.36e-3, delta=0.005e-3)
        self.assertAlmostEqual(rows[1e-3][1], 4.53e-7, delta=0.005e-7)
        self.assertAlmostEqual(rows[1e-5][0], 1.36e-5, delta=0.005e-5)
        self.assertAlmostEqual(rows[1e-5][1], 5.86e-11, delta=0.005e-11)
        self.assertAlmostEqual(rows[1e-8][0], 6.60e-9, delta=0.005e-9)
        self.assertAlmostEqual(rows[1e-8][1], 6.60e-9, delta=0.005e-9)
        self.assertAlmostEqual(rows[1e-10][0], 1.55e-6, delta=0.005e-6)
        self.assertAlmostEqual(rows[1e-10][1], 6.73e-7, delta=0.005e-7)
        best_fwd = min(rows, key=lambda h: rows[h][0])
        best_cen = min(rows, key=lambda h: rows[h][1])
        self.assertEqual(best_fwd, 1e-8)
        self.assertIn(best_cen, (1e-5, 1e-7))
        # Truncation constants e/2 and e/6.
        self.assertAlmostEqual(math.e / 2, 1.359141, places=6)
        self.assertAlmostEqual(math.e / 6, 0.453047, places=6)
        self.assertAlmostEqual(2.2e-16 ** 0.5, 1.48e-8, delta=0.01e-8)
        self.assertAlmostEqual(2.2e-16 ** (1 / 3), 6.04e-6, delta=0.01e-6)


class TestGradientDescent(unittest.TestCase):
    def test_quadratic_rates(self):
        self.assertAlmostEqual(2 / 11, 0.181818, places=6)
        self.assertAlmostEqual(9 / 11, 0.818182, places=6)
        self.assertAlmostEqual(math.log(1e-6) / math.log(9 / 11), 68.85, places=2)
        self.assertAlmostEqual(math.log(1e-6) / math.log(0.9), 131.13, places=2)
        self.assertAlmostEqual(math.log(1e-6) / math.log(0.95), 269.34, places=2)
        norms = c.gd_quadratic((1, 10), 0.1, (1, 1), 50)
        self.assertAlmostEqual(norms[1], 0.9, places=12)       # the steep coordinate is gone
        self.assertAlmostEqual(norms[50], 0.9 ** 50, places=12)
        self.assertGreater(c.gd_quadratic((1, 10), 0.21, (1, 1), 60)[60], 300)
        self.assertAlmostEqual(abs(1 - 0.21 * 10), 1.1)

    def test_figure_coordinates_match_code(self):
        chapter = Path(__file__).resolve().parents[2] / "book/parts/mathematics/calculus-optimization"
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for name, eta in FIGURE_ETAS.items():
                norms = c.gd_quadratic((1, 10), eta, (1, 1), 60)
                block = re.search(r"%% gd:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: curve {name} not found")
                points = [tuple(map(float, xy.split(",")))
                          for xy in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([int(k) for k, _ in points], FIGURE_STEPS)
                for k, got in points:
                    self.assertAlmostEqual(got / norms[int(k)], 1, delta=0.001)

    def test_nonconvex_start_decides_the_minimum(self):
        df = NONCONVEX_DF.__func__
        f = lambda x: x ** 4 - 3 * x ** 2 + x
        left, right = c.gd_1d(df, 0.1, 0.01, 2000), c.gd_1d(df, 0.2, 0.01, 2000)
        self.assertAlmostEqual(left, -1.300840, places=6)
        self.assertAlmostEqual(f(left), -3.513905, places=6)
        self.assertAlmostEqual(right, 1.130901, places=6)
        self.assertAlmostEqual(f(right), -1.070230, places=6)
        # The local maximum between them.
        lo, hi = 0.1, 0.2
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if df(mid) > 0 else (lo, mid)
        self.assertAlmostEqual(mid, 0.169938, places=6)
        self.assertAlmostEqual(df(0.1), 0.404, places=12)
        self.assertAlmostEqual(df(0.2), -0.168, places=12)
        self.assertAlmostEqual(12 * left ** 2 - 6, 14.306203, places=5)
        self.assertAlmostEqual(12 * right ** 2 - 6, 9.347248, places=5)

    def test_newton_squares_the_error(self):
        xs = c.newton_1d(lambda x: 1 - 1 / x, lambda x: 1 / x ** 2, 0.5, 5)
        self.assertEqual(xs[:5], [0.5, 0.75, 0.9375, 0.99609375, 0.9999847412109375])
        for a, b in zip(xs, xs[1:]):
            self.assertAlmostEqual(1 - b, (1 - a) ** 2, places=15)
        self.assertEqual(c.newton_1d(lambda x: 1 - 1 / x, lambda x: 1 / x ** 2, 2.5, 1)[1], -1.25)


class TestConstrained(unittest.TestCase):
    def test_budget(self):
        x, y, lam = c.budget_allocation(3, 2, 9)
        self.assertAlmostEqual(x, 5.6)
        self.assertAlmostEqual(y, 3.4)
        self.assertAlmostEqual(lam, 0.454545, places=6)
        self.assertAlmostEqual(3 / (1 + x), 2 / (1 + y))
        self.assertAlmostEqual(3 * 11 / 5, 6.6)
        self.assertAlmostEqual(c.budget_value(3, 2, 9), 8.624418, places=6)
        self.assertAlmostEqual(c.budget_value(3, 2, 10) - c.budget_value(3, 2, 9), 0.435057, places=6)
        # A brute-force search over x agrees with the Lagrange solution.
        best = max((i / 1000 for i in range(9001)),
                   key=lambda t: 3 * math.log1p(t) + 2 * math.log1p(9 - t))
        self.assertAlmostEqual(best, 5.6)

    def test_kkt_one_dimension(self):
        # min (x - 2)^2 s.t. x <= c: stationarity 2(x - 2) + mu = 0, mu >= 0, mu (x - c) = 0.
        x, mu = 1, -2 * (1 - 2)
        self.assertEqual((x, mu), (1, 2))
        x, mu = 2, 0
        self.assertEqual(2 * (x - 2) + mu, 0)


class TestSGD(unittest.TestCase):
    def test_running_mean(self):
        self.assertEqual(c.sgd_running_mean([2, 4, 9, 5]), [2.0, 3.0, 5.0, 5.0])

    def test_minibatch_variance(self):
        v = c.minibatch_gradient_variance()
        self.assertAlmostEqual(v[0], 0.9660, places=4)
        self.assertAlmostEqual(v[1], 0.9739, places=4)
        self.assertAlmostEqual(v[10], 0.0931, places=4)
        self.assertAlmostEqual(v[100], 0.00989, places=5)
        self.assertAlmostEqual(v[0] / 10, 0.0966, places=4)
        self.assertAlmostEqual(v[0] / 100, 0.00966, places=5)


class TestAgainstLibraries(unittest.TestCase):
    def test_against_numpy_and_torch(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("numpy/torch not installed; run `make venv`")
        self.assertTrue(np.allclose(np.linalg.eigvalsh([[2, 3], [3, 4]]), [3 - 10 ** 0.5, 3 + 10 ** 0.5]))
        self.assertTrue(np.allclose(np.linalg.eigvalsh(np.diag([1.0, 10.0])), [1, 10]))
        w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)
        loss = (torch.sigmoid(w * 2 + b) - 1) ** 2
        loss.backward()
        mine_w, mine_b = c.Value(0.5), c.Value(-0.5)
        c.neuron_loss(mine_w, mine_b, 2.0, 1.0).backward()
        self.assertAlmostEqual(w.grad.item(), mine_w.grad, places=12)
        self.assertAlmostEqual(b.grad.item(), mine_b.grad, places=12)
