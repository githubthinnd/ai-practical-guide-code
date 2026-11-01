"""Reproduce every number printed in the chapter "Neural networks from first principles"."""
import copy
import itertools
import math
import unittest

from aiguide import neural_nets as nn

X_HAND = [1, 2]
W1_HAND = [[0.1, 0.2], [-0.3, 0.4]]
B1_HAND = [0, 0.1]
W2_HAND = [0.7, -0.5]
B2_HAND = 0.2


class TestPerceptron(unittest.TestCase):
    def test_and_converges(self):
        w, b, updates = nn.perceptron_train(nn.AND)
        self.assertEqual((w, b), ([2.0, 1.0], -2.0))
        self.assertEqual(len(updates), 10)
        self.assertEqual(updates[0], (1, (1, 1), 1, [1.0, 1.0], 1.0))
        self.assertEqual(updates[1], (2, (0, 0), 0, [1.0, 1.0], 0.0))
        self.assertEqual(updates[-1][0], 5)
        for x, y in nn.AND:
            self.assertEqual(1 if 2 * x[0] + x[1] - 2 > 0 else 0, y)

    def test_xor_never_converges(self):
        w, b, updates = nn.perceptron_train(nn.XOR, epochs=50)
        self.assertEqual(len(updates), 197)
        wrong = sum((1 if sum(a * c for a, c in zip(w, x)) + b > 0 else 0) != y for x, y in nn.XOR)
        self.assertGreater(wrong, 0)

    def test_no_line_separates_xor_on_a_grid(self):
        grid = [i / 4 for i in range(-12, 13)]
        for w1, w2, b in itertools.product(grid, grid, grid):
            ok = all((w1 * x1 + w2 * x2 + b > 0) == (y == 1) for (x1, x2), y in nn.XOR)
            self.assertFalse(ok)

    def test_xor_net(self):
        self.assertEqual([nn.xor_net(*x) for x, _ in nn.XOR], [0.0, 1.0, 1.0, 0.0])


class TestActivations(unittest.TestCase):
    def test_values_and_derivatives(self):
        table = {"sigmoid": ([0.119203, 0.5, 0.880797], [0.104994, 0.25, 0.104994]),
                 "tanh": ([-0.964028, 0.0, 0.964028], [0.070651, 1.0, 0.070651]),
                 "relu": ([0.0, 0.0, 2.0], [0.0, 0.0, 1.0]),
                 "gelu": ([-0.0455, 0.0, 1.9545], [-0.085232, 0.5, 1.085232])}
        for name, (vals, ders) in table.items():
            f, df = nn.ACTIVATIONS[name]
            for z, v, d in zip((-2, 0, 2), vals, ders):
                self.assertAlmostEqual(f(z), v, places=4 if name == "gelu" else 6)
                self.assertAlmostEqual(df(z), d, places=6)
                h = 1e-6
                if not (name == "relu" and z == 0):
                    self.assertAlmostEqual((f(z + h) - f(z - h)) / (2 * h), df(z), places=6)

    def test_vanishing_product(self):
        self.assertAlmostEqual(0.25 ** 10, 9.536743e-7, places=12)


class TestUniversalApproximation(unittest.TestCase):
    def test_relu_interpolation_error(self):
        f = lambda x: x * x                                       # noqa: E731
        for k in (1, 2, 4, 8, 16):
            self.assertAlmostEqual(nn.max_error(f, nn.relu_interpolant(f, k)), 1 / (4 * k * k), places=12)
        g = nn.relu_interpolant(f, 2)
        for x, want in zip((0, 0.25, 0.5, 0.75, 1), (0.0, 0.125, 0.25, 0.625, 1.0)):
            self.assertAlmostEqual(g(x), want, places=12)


class TestBackprop(unittest.TestCase):
    def setUp(self):
        self.r = nn.two_layer_pass(X_HAND, W1_HAND, B1_HAND, W2_HAND, B2_HAND, 1)

    def test_forward(self):
        r = self.r
        self.assertEqual([round(v, 12) for v in r["z1"]], [0.5, 0.6])
        self.assertAlmostEqual(r["z2"], 0.25, places=12)
        self.assertAlmostEqual(r["p"], 0.562177, places=6)
        self.assertAlmostEqual(r["loss"], 0.575939, places=6)

    def test_backward(self):
        r = self.r
        self.assertAlmostEqual(r["d2"], -0.437823, places=6)
        for got, want in zip(r["g_w2"], [-0.218912, -0.262694]):
            self.assertAlmostEqual(got, want, places=6)
        for got, want in zip(r["d1"], [-0.306476, 0.218912]):
            self.assertAlmostEqual(got, want, places=6)
        for row, wrow in zip(r["g_W1"], [[-0.306476, -0.612953], [0.218912, 0.437823]]):
            for got, want in zip(row, wrow):
                self.assertAlmostEqual(got, want, places=6)

    def test_printed_steps_are_self_consistent(self):
        self.assertAlmostEqual(0.562177 - 1, -0.437823, places=6)
        self.assertAlmostEqual(-0.437823 * 0.5, -0.218912, places=6)
        self.assertAlmostEqual(-0.437823 * 0.6, -0.262694, places=6)
        self.assertAlmostEqual(-0.437823 * 0.7, -0.306476, places=6)
        self.assertAlmostEqual(-0.437823 * -0.5, 0.218912, places=6)
        self.assertAlmostEqual(-0.306476 * 2, -0.612952, places=6)
        # The book prints dL/dW1 to 5 decimals, so both the exact value and the product of the
        # printed 6-decimal factors round to the printed entries.
        for exact, printed in zip(sum(self.r["g_W1"], []), [-0.30648, -0.61295, 0.21891, 0.43782]):
            self.assertEqual(round(exact, 5), printed)
        for prod, printed in zip([-0.306476 * 1, -0.306476 * 2, 0.218912 * 1, 0.218912 * 2],
                                 [-0.30648, -0.61295, 0.21891, 0.43782]):
            self.assertEqual(round(prod, 5), printed)

    def test_finite_difference(self):
        def loss(W1):
            return nn.two_layer_pass(X_HAND, W1, B1_HAND, W2_HAND, B2_HAND, 1)["loss"]
        e = 1e-6
        for i, j in itertools.product(range(2), range(2)):
            up, down = copy.deepcopy(W1_HAND), copy.deepcopy(W1_HAND)
            up[i][j] += e
            down[i][j] -= e
            self.assertAlmostEqual((loss(up) - loss(down)) / (2 * e), self.r["g_W1"][i][j], places=7)

    def test_one_step(self):
        self.assertAlmostEqual(
            nn.gd_step_two_layer(X_HAND, W1_HAND, B1_HAND, W2_HAND, B2_HAND, 1, 0.5), 0.189369, places=6)

    def test_cost(self):
        self.assertEqual(nn.param_count([784, 128, 10]), 101770)
        self.assertEqual(784 * 128 + 128 + 128 * 10 + 10, 101770)
        self.assertEqual(nn.mlp_flops([784, 128, 10]), (203264, 205824))
        self.assertEqual(2 * (784 * 128 + 128 * 10), 203264)
        self.assertEqual(nn.mlp_flops([512] * 5), (4 * 2 * 512 * 512, 7 * 2 * 512 * 512))


class TestLossGradients(unittest.TestCase):
    def test_confident_mistake(self):
        bce, mse = nn.logit_gradients(-5, 1)
        self.assertAlmostEqual(nn.sigmoid(-5), 0.006693, places=6)
        self.assertAlmostEqual(bce, -0.993307, places=6)
        self.assertAlmostEqual(mse, -0.013207, places=6)
        self.assertAlmostEqual(bce / mse, 75.21, places=2)


class TestNumpyMLP(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed; run `make venv`")

    def test_training_and_baseline(self):
        X, y = nn.circles()
        self.assertAlmostEqual(float(y.mean()), 0.5525)
        self.assertAlmostEqual(nn.accuracy(nn.train_logistic(X, y), y), 0.5525)
        net, history = nn.train_mlp(X, y)
        self.assertAlmostEqual(history[0][1], 0.619603, places=6)
        self.assertAlmostEqual(history[-1][1], 0.007812, places=6)
        self.assertAlmostEqual(nn.accuracy(net.p, y), 0.9975)
        Xt, yt = nn.circles(1000, 1)
        self.assertAlmostEqual(nn.accuracy(net.forward(Xt), yt), 0.997)

    def test_gradient_check(self):
        X, y = nn.circles()
        self.assertLess(nn.gradient_check(nn.MLP(2, 16, 0), X, y), 1e-6)

    def test_matches_scalar_hand_example(self):
        import numpy as np
        net = nn.MLP(2, 2)
        net.W1 = np.array(W1_HAND).T
        net.b1 = np.array(B1_HAND)
        net.w2 = np.array(W2_HAND)
        net.b2 = B2_HAND
        net.forward(np.array([X_HAND], dtype=float))
        net.backward(np.array([1.0]))
        r = nn.two_layer_pass(X_HAND, W1_HAND, B1_HAND, W2_HAND, B2_HAND, 1)
        np.testing.assert_allclose(net.g_W1.T, np.array(r["g_W1"]), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
