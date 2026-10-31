"""Reproduce every number printed in the chapter "Linear models" (worked examples)."""
import math
import unittest

from aiguide import linear_models as lm

X = [[1.0], [2.0], [3.0], [4.0]]
Y = [2.0, 3.0, 5.0, 6.0]
X_CLF = [[float(v)] for v in range(6)]
Y_CLF = [0, 0, 1, 0, 1, 1]


class TestLinearRegression(unittest.TestCase):
    def test_normal_equations_by_hand(self):
        Xb = lm.add_bias(X)
        self.assertEqual(lm.gram(Xb), [[4.0, 10.0], [10.0, 30.0]])
        self.assertEqual(lm.at_vec(Xb, Y), [16.0, 47.0])
        b, w = lm.ols(X, Y)
        self.assertAlmostEqual(b, 0.5, places=12)
        self.assertAlmostEqual(w, 1.4, places=12)
        preds = lm.matvec(Xb, [b, w])
        for p, e in zip(preds, [1.9, 3.3, 4.7, 6.1]):
            self.assertAlmostEqual(p, e, places=12)
        self.assertAlmostEqual(lm.mse(X, Y, [b, w]), 0.05, places=12)

    def test_noise_variance_estimates(self):
        sse = lm.mse(X, Y, lm.ols(X, Y)) * len(Y)
        self.assertAlmostEqual(sse, 0.2, places=12)
        self.assertAlmostEqual(sse / 4, 0.05, places=12)   # MLE, divides by n
        self.assertAlmostEqual(sse / 2, 0.1, places=12)    # unbiased, divides by n - p

    def test_gradient_descent(self):
        w1, hist = lm.gd_mse(X, Y, lr=0.05, steps=1)
        self.assertAlmostEqual(hist[0], 18.5, places=12)
        self.assertAlmostEqual(w1[0], 0.4, places=12)
        self.assertAlmostEqual(w1[1], 1.175, places=12)
        self.assertAlmostEqual(lm.mse(X, Y, w1), 0.5521875, places=12)
        w, hist = lm.gd_mse(X, Y, lr=0.05, steps=1000)
        self.assertAlmostEqual(w[0], 0.5, places=4)
        self.assertAlmostEqual(w[1], 1.4, places=4)
        self.assertLess(abs(w[0] - 0.5), 1e-8)
        self.assertLess(abs(w[1] - 1.4), 1e-8)
        self.assertAlmostEqual(0.985 ** 1000, 2.7e-7, delta=0.1e-7)   # error contraction

    def test_hessian_eigenvalues_and_stability(self):
        # H = (2/n) X^T X = [[2, 5], [5, 15]]; eigenvalues of a 2x2 symmetric matrix
        tr, det = 17.0, 2.0 * 15.0 - 25.0
        lmax = (tr + math.sqrt(tr * tr - 4 * det)) / 2
        lmin = (tr - math.sqrt(tr * tr - 4 * det)) / 2
        self.assertAlmostEqual(lmax, 16.7006, places=4)
        self.assertAlmostEqual(lmin, 0.2994, places=4)
        self.assertAlmostEqual(2 / lmax, 0.1198, places=4)
        _, hist = lm.gd_mse(X, Y, lr=0.13, steps=50)   # above 2/lmax: diverges
        self.assertGreater(hist[-1], hist[0])


class TestPolynomialAndRegularization(unittest.TestCase):
    def test_quadratic_features(self):
        x, y = [-1.0, 0.0, 1.0, 2.0], [1.0, 0.0, 1.0, 4.0]
        lin = lm.ols([[v] for v in x], y)
        self.assertAlmostEqual(lin[0], 1.0, places=12)
        self.assertAlmostEqual(lin[1], 1.0, places=12)
        self.assertAlmostEqual(lm.mse([[v] for v in x], y, lin) * 4, 4.0, places=12)
        quad = lm.ols([[v, v * v] for v in x], y)
        for got, exp in zip(quad, [0.0, 0.0, 1.0]):
            self.assertAlmostEqual(got, exp, places=12)

    def test_ridge(self):
        b, w = lm.ridge(X, Y, lam=1.0)
        self.assertAlmostEqual(w, 7 / 6, places=12)
        self.assertAlmostEqual(b, 4 - 2.5 * 7 / 6, places=12)
        self.assertAlmostEqual(w, 1.166667, places=6)
        self.assertAlmostEqual(b, 1.083333, places=6)
        self.assertAlmostEqual(lm.ridge(X, Y, lam=0.0)[1], 1.4, places=12)

    def test_lasso_soft_threshold(self):
        self.assertEqual(lm.lasso_1d([1, 2, 3, 4], Y, 2.0), [1.5, 1.0])
        self.assertEqual(lm.lasso_1d([1, 2, 3, 4], Y, 7.0)[1], 0.0)
        self.assertEqual(lm.lasso_1d([1, 2, 3, 4], Y, 10.0), [4.0, 0.0])


class TestLogisticAndSoftmax(unittest.TestCase):
    def test_sigmoid_and_log_odds(self):
        self.assertEqual(lm.sigmoid(0.0), 0.5)
        self.assertAlmostEqual(math.log(0.8 / 0.2), 1.386294, places=6)
        self.assertAlmostEqual(lm.sigmoid(math.log(4)), 0.8, places=12)
        self.assertAlmostEqual(lm.sigmoid(-800.0), 0.0, places=300)   # no overflow

    def test_one_gradient_step(self):
        w0 = [0.0, 0.0]
        self.assertAlmostEqual(lm.logistic_loss(X_CLF, Y_CLF, w0), math.log(2), places=12)
        self.assertAlmostEqual(math.log(2), 0.693147, places=6)
        g = lm.logistic_grad(X_CLF, Y_CLF, w0)
        self.assertAlmostEqual(g[0], 0.0, places=12)
        self.assertAlmostEqual(g[1], -3.5 / 6, places=12)
        w1 = [wi - 0.5 * gi for wi, gi in zip(w0, g)]
        self.assertAlmostEqual(w1[1], 0.291667, places=6)
        self.assertAlmostEqual(lm.logistic_loss(X_CLF, Y_CLF, w1), 0.614973, places=6)

    def test_gradient_matches_finite_differences(self):
        w, h = [-0.3, 0.7], 1e-6
        g = lm.logistic_grad(X_CLF, Y_CLF, w)
        for j in range(2):
            wp, wm = list(w), list(w)
            wp[j] += h
            wm[j] -= h
            fd = (lm.logistic_loss(X_CLF, Y_CLF, wp) - lm.logistic_loss(X_CLF, Y_CLF, wm)) / (2 * h)
            self.assertAlmostEqual(g[j], fd, places=8)

    def test_newton_mle(self):
        b, w = lm.logistic_newton(X_CLF, Y_CLF)
        g = lm.logistic_grad(X_CLF, Y_CLF, [b, w])
        self.assertLess(max(abs(v) for v in g), 1e-12)
        self.assertAlmostEqual(b, -3.035069, places=6)
        self.assertAlmostEqual(w, 1.214028, places=6)
        self.assertAlmostEqual(-b / w, 2.5, places=6)   # decision boundary
        self.assertAlmostEqual(lm.logistic_loss(X_CLF, Y_CLF, [b, w]), 0.412998, places=6)
        probs = [lm.sigmoid(b + w * x[0]) for x in X_CLF]
        for got, exp in zip(probs, [0.0459, 0.1393, 0.3527, 0.6473, 0.8607, 0.9541]):
            self.assertAlmostEqual(got, exp, places=4)

    def test_softmax_cross_entropy(self):
        z = [2.0, 1.0, 0.0]
        self.assertAlmostEqual(lm.cross_entropy(z, 0), 0.407606, places=6)
        g = lm.softmax_grad(z, 0)
        for got, exp in zip(g, [-0.334759, 0.244728, 0.090031]):
            self.assertAlmostEqual(got, exp, places=6)
        self.assertAlmostEqual(sum(g), 0.0, places=12)

    def test_poisson_glm(self):
        self.assertAlmostEqual(lm.poisson_mean(0.5, 0.3, 2.0), 3.004166, places=6)


class TestAgainstScikitLearn(unittest.TestCase):
    """Runs only when the project venv is installed (make venv)."""

    def test_same_coefficients(self):
        try:
            from aiguide.linear_models_sklearn import sklearn_results
        except ImportError:
            self.skipTest("numpy/scikit-learn not installed; run `make venv`")
        ref = sklearn_results()
        ours = {
            "ols": lm.ols(X, Y),
            "ridge": lm.ridge(X, Y, 1.0),
            "lasso": lm.lasso_1d([1, 2, 3, 4], Y, 2.0),
            "logistic": lm.logistic_newton(X_CLF, Y_CLF),
        }
        for key, (b, w) in ours.items():
            places = 4 if key == "logistic" else 6
            self.assertAlmostEqual(ref[key][0], b, places=places, msg=key)
            self.assertAlmostEqual(ref[key][1], w, places=places, msg=key)


if __name__ == "__main__":
    unittest.main()


class TestRemainingChapterNumbers(unittest.TestCase):
    """Numbers quoted in the text, the separable-data pitfall and exercise answers."""

    def test_condition_number(self):
        tr, det = 17.0, 5.0
        disc = math.sqrt(tr * tr - 4 * det)
        self.assertAlmostEqual((tr + disc) / (tr - disc), 55.8, delta=0.05)
        self.assertAlmostEqual(1 - 0.05 * (tr - disc) / 2, 0.985, places=3)

    def test_softmax_intermediate_values(self):
        e = [math.exp(v) for v in (2.0, 1.0, 0.0)]
        self.assertAlmostEqual(e[0], 7.389, places=3)
        self.assertAlmostEqual(e[1], 2.718, places=3)
        self.assertAlmostEqual(sum(e), 11.107, places=3)
        self.assertAlmostEqual(e[0] / sum(e), 0.665241, places=6)

    def test_poisson_rate_ratio(self):
        self.assertAlmostEqual(math.exp(0.3), 1.349859, places=6)

    def test_separable_data_has_no_mle(self):
        y_sep = [0, 0, 0, 1, 1, 1]
        w = [0.0, 0.0]
        norms, losses = [], []
        for step in range(5000):
            g = lm.logistic_grad(X_CLF, y_sep, w)
            w = [wi - 1.0 * gi for wi, gi in zip(w, g)]
            if step in (999, 4999):
                norms.append(math.hypot(*w))
                losses.append(lm.logistic_loss(X_CLF, y_sep, w))
        self.assertGreater(norms[1], norms[0])      # weights keep growing
        self.assertLess(losses[1], losses[0])       # loss keeps decreasing towards 0
        self.assertGreater(losses[1], 0.0)

    def test_exercise_answers(self):
        b, w = lm.ols([[0.0], [1.0], [2.0]], [1.0, 3.0, 4.0])
        self.assertAlmostEqual(b, 7 / 6, places=12)
        self.assertAlmostEqual(w, 1.5, places=12)
        g = lm.logistic_grad([[1.0], [2.0]], [1, 0], [0.0, 0.0])
        self.assertAlmostEqual(g[0], 0.0, places=12)
        self.assertAlmostEqual(g[1], 0.25, places=12)


class TestPenalizedInterceptBug(unittest.TestCase):
    """Pitfall in Section 'Implementation from scratch': penalizing the intercept (exercise A2)."""

    def test_wrong_ridge_differs(self):
        Xb = lm.add_bias(X)
        A = lm.gram(Xb)
        for j in range(2):
            A[j][j] += 1.0
        wrong = lm.solve(A, lm.at_vec(Xb, Y))
        self.assertAlmostEqual(wrong[0], 26 / 55, places=12)
        self.assertAlmostEqual(wrong[1], 75 / 55, places=12)
        self.assertAlmostEqual(wrong[0], 0.472727, places=6)
        self.assertAlmostEqual(wrong[1], 1.363636, places=6)
        right = lm.ridge(X, Y, 1.0)
        self.assertGreater(abs(right[0] - wrong[0]), 0.5)


class TestPlainWordsExamples(unittest.TestCase):
    """Numbers used in the 'In plain words' boxes of the chapter."""

    def test_log_loss_penalties(self):
        self.assertAlmostEqual(-math.log(0.01), 4.605170, places=6)
        self.assertAlmostEqual(-math.log(0.6), 0.510826, places=6)

    def test_delivery_time_illustration(self):
        self.assertEqual(10 + 3 * 5, 25)

    def test_coin_mle(self):
        # Bernoulli likelihood p^7 (1-p)^3 is maximized at p = 7/10
        grid = [i / 1000 for i in range(1, 1000)]
        best = max(grid, key=lambda p: 7 * math.log(p) + 3 * math.log(1 - p))
        self.assertAlmostEqual(best, 0.7, places=12)


class TestStepByStepIntermediates(unittest.TestCase):
    """Intermediate values shown line by line in the restructured worked examples."""

    def test_ols_checks(self):
        res = [0.1, -0.3, 0.3, -0.1]
        self.assertAlmostEqual(sum(xi * r for xi, r in zip([1, 2, 3, 4], res)), 0.0, places=12)
        self.assertEqual([round(xi * r, 10) for xi, r in zip([1, 2, 3, 4], res)], [0.1, -0.6, 0.9, -0.4])
        self.assertEqual([round(r * r, 10) for r in res], [0.01, 0.09, 0.09, 0.01])

    def test_gradient_step_intermediates(self):
        self.assertEqual(4 + 9 + 25 + 36, 74)
        w1 = [0.4, 1.175]
        preds = lm.matvec(lm.add_bias(X), w1)
        for got, exp in zip(preds, [1.575, 2.75, 3.925, 5.1]):
            self.assertAlmostEqual(got, exp, places=12)
        res = [p - t for p, t in zip(preds, Y)]
        for got, exp in zip(res, [-0.425, -0.25, -1.075, -0.9]):
            self.assertAlmostEqual(got, exp, places=12)
        sq = [r * r for r in res]
        for got, exp in zip(sq, [0.180625, 0.0625, 1.155625, 0.81]):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertAlmostEqual(sum(sq), 2.20875, places=12)

    def test_poly_and_softmax_intermediates(self):
        x, y = [-1, 0, 1, 2], [1, 0, 1, 4]
        dx = [v - 0.5 for v in x]
        dy = [v - 1.5 for v in y]
        self.assertEqual([a * b for a, b in zip(dx, dy)], [0.75, 0.75, -0.25, 3.75])
        self.assertEqual([a * a for a in dx], [2.25, 0.25, 0.25, 2.25])
        e = [math.exp(2), math.exp(1), 1.0]
        for got, exp in zip(e + [sum(e)], [7.389056, 2.718282, 1.0, 11.107338]):
            self.assertAlmostEqual(got, exp, places=6)
        # quotients of the six-digit intermediates must reproduce the printed probabilities
        for got, exp in zip([7.389056 / 11.107338, 2.718282 / 11.107338, 1 / 11.107338],
                            [0.665241, 0.244728, 0.090031]):
            self.assertAlmostEqual(got, exp, places=6)
        self.assertAlmostEqual(math.exp(0.3), 1.35, places=2)
