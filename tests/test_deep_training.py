"""Reproduce every number printed in the chapter "Training deep networks effectively"."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import torch
    from aiguide import deep_training as dt
    from aiguide.memo import memo_module
    dt = memo_module(dt)   # expensive experiments cached on disk, see aiguide/memo.py
except ImportError:                          # torch is in the `dl` extra; run `make venv`
    torch = None


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestInitialization(unittest.TestCase):
    MEASURED = {"small": (0.1134, 2.851e-10, 0.0), "default": (0.4092, 1.464e-4, 7.578e-20),
                "xavier": (0.7090, 0.02593, 3.403e-8), "he": (1.003, 0.8298, 1.142)}
    THEORY = {"small": (0.1131, 3.436e-10, 4.789e-48), "default": (0.4082, 1.286e-4, 3.517e-20),
              "xavier": (0.7071, 0.03125, 2.980e-8), "he": (1.0, 1.0, 1.0)}

    def test_per_layer_factor(self):
        n = 256
        got = [n * dt.VARIANCE[k](n) / 2 for k in ("small", "default", "xavier", "he")]
        for g, want in zip(got, [0.0128, 1 / 6, 0.5, 1.0]):
            self.assertAlmostEqual(g, want, places=12)

    def test_theory_and_measurement(self):
        for kind in self.MEASURED:
            rms = dt.activation_rms(kind)
            for i, layer in enumerate((1, 10, 50)):
                self.assertTrue(math.isclose(dt.theory_rms(kind, layer), self.THEORY[kind][i], rel_tol=5e-4))
                if self.MEASURED[kind][i] == 0.0:
                    self.assertEqual(rms[layer], 0.0)            # float32 underflow
                else:
                    self.assertTrue(math.isclose(rms[layer], self.MEASURED[kind][i], rel_tol=5e-4))


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestGradients(unittest.TestCase):
    def test_ratios(self):
        s2 = math.sqrt(2)
        cases = {("sigmoid", 1.0): (6.73e-13, 6.7e-13, 1.7e-12), ("tanh", 1.0): (0.366, 0.24, 0.71),
                 ("relu", s2): (0.502, 0.49, 1.19), ("relu", 1.5 * s2): (1136, 1100, 2700),
                 ("relu", 0.5 * s2): (9.56e-7, 9.5e-7, 2.3e-6)}
        for (act, gain), (seed0, lo, hi) in cases.items():
            r = [dt.gradient_ratio(act, gain, seed=s) for s in range(5)]
            self.assertTrue(math.isclose(r[0], seed0, rel_tol=3e-3), (act, gain, r[0]))
            self.assertTrue(lo <= min(r) and max(r) <= hi, (act, gain, r))

    def test_relu_theory(self):
        self.assertAlmostEqual(1.5 ** 19, 2216.8, places=1)
        self.assertAlmostEqual(0.5 ** 19, 1.907e-6, places=9)

    def test_clip(self):
        total, g = dt.clip_example()
        self.assertEqual(total, 5.0)
        self.assertAlmostEqual(g[0], 0.6, places=6)
        self.assertAlmostEqual(g[1], 0.8, places=6)


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestNormalization(unittest.TestCase):
    def test_three_norms(self):
        bn, ln, rms, rmean, rvar = dt.norms_demo()
        want_bn = [[-1, 0, -1, 1], [1, 0, 1, -1]]
        want_ln = [[-1.0690, -0.5345, 0.0, 1.6036], [0.0, -0.8165, 1.6330, -0.8165]]
        want_rms = [[0.2828, 0.5657, 0.8485, 1.6971], [0.9258, 0.6172, 1.5430, 0.6172]]
        for got, want in ((bn, want_bn), (ln, want_ln), (rms, want_rms)):
            for i in range(2):
                for j in range(4):
                    self.assertAlmostEqual(got[i, j].item(), want[i][j], places=4)
        for g, w in zip(rmean, [0.2, 0.2, 0.4, 0.4]):
            self.assertAlmostEqual(g, w, places=6)
        for g, w in zip(rvar, [1.1, 0.9, 1.1, 1.7]):
            self.assertAlmostEqual(g, w, places=6)

    def test_hand_statistics(self):
        self.assertAlmostEqual(math.sqrt(3.5), 1.8708, places=4)
        self.assertAlmostEqual(math.sqrt(1.5), 1.2247, places=4)
        self.assertAlmostEqual(math.sqrt(12.5), 3.5355, places=4)
        self.assertAlmostEqual(math.sqrt(10.5), 3.2404, places=4)

    def test_batch_of_one(self):
        self.assertIn("Expected more than 1 value per channel", dt.batchnorm_single_example())


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestResidual(unittest.TestCase):
    def test_scalar_chain(self):
        self.assertAlmostEqual(0.5 ** 10, 0.000977, places=6)
        self.assertEqual(6 ** 5, 7776)
        self.assertAlmostEqual(1.05 ** 10, 1.6289, places=4)

    @reference_numbers
    def test_training(self):
        want = {(10, False, "sgd"): 0.0018, (30, False, "sgd"): 0.6810, (50, False, "sgd"): 0.6876,
                (10, True, "sgd"): 0.0146, (30, True, "sgd"): 0.0092, (50, True, "sgd"): 0.0194,
                (10, False, "adam"): 0.0008, (10, True, "adam"): 0.0040, (30, True, "adam"): 0.0029,
                (50, True, "adam"): 0.0034}
        for (d, res, opt), w in want.items():
            self.assertAlmostEqual(dt.train_deep(d, res, opt), w, places=4, msg=(d, res, opt))
        for d in (30, 50):
            self.assertLess(dt.train_deep(d, False, "adam"), 1e-5)
        self.assertAlmostEqual(math.log(2), 0.6931, places=4)


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestOptimizers(unittest.TestCase):
    def test_quadratic(self):
        got = {k: dt.quadratic_steps(f) for k, f in dt.OPTIMIZERS.items()}
        self.assertEqual(got, {"sgd": 343, "momentum": 169, "heavy-ball": 69, "adam": 82})
        self.assertIsNone(dt.quadratic_steps(lambda p: torch.optim.SGD(p, lr=0.021)))

    def test_sgd_theory(self):
        t = math.log(2e-6) / (2 * math.log(0.981))
        self.assertAlmostEqual(t, 342.03, places=2)
        self.assertEqual(math.ceil(t), 343)
        self.assertAlmostEqual(4 / 121, 0.03306, places=5)
        self.assertAlmostEqual((9 / 11) ** 2, 0.6694, places=4)
        self.assertAlmostEqual(9 / 11, 0.818, places=3)

    def test_momentum_half_square(self):
        for beta, first, last in ((0.0, [0.9, 0.81, 0.729], 2.6561e-5), (0.9, [0.9, 0.72, 0.486], 0.0037387),
                                  (1.0, [0.9, 0.71, 0.449], 0.8893)):
            p = dt.momentum_on_half_square(beta)
            for g, w in zip(p[1:4], first):
                self.assertAlmostEqual(g, w, places=9)
            self.assertTrue(math.isclose(p[100], last, rel_tol=1e-4), (beta, p[100]))

    def test_adam_first_step(self):
        for v in dt.adam_first_step():
            self.assertAlmostEqual(v, -0.001, places=7)

    def test_decoupled_decay(self):
        for wd in (0.01, 1.0):
            a = dt.decay_only(torch.optim.Adam, wd)
            self.assertAlmostEqual(a[0], 0.9017, places=4)
            self.assertAlmostEqual(a[1], 9.9002, places=4)
        w = dt.decay_only(torch.optim.AdamW, 0.01)
        self.assertAlmostEqual(w[0], (1 - 1e-5) ** 100, places=12)
        self.assertAlmostEqual(w[0], 0.9990, places=4)
        self.assertAlmostEqual(w[1], 9.9900, places=4)
        w = dt.decay_only(torch.optim.AdamW, 1.0)
        self.assertAlmostEqual(w[0], (1 - 1e-3) ** 100, places=12)
        self.assertAlmostEqual(w[0], 0.9048, places=4)
        self.assertAlmostEqual(w[1], 9.0479, places=4)

    def test_schedule(self):
        got = [dt.warmup_cosine(t, 1e-3, 100, 1000) for t in (50, 100, 550, 775, 1000)]
        for g, w in zip(got, [5e-4, 1e-3, 5e-4, 1.4645e-4, 0.0]):
            self.assertAlmostEqual(g, w, places=8)
        c = dt.torch_cosine(1e-3, 900)
        self.assertLess(max(abs(c[i] - dt.warmup_cosine(i + 100, 1e-3, 100, 1000)) for i in range(901)), 1e-15)


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestRegularization(unittest.TestCase):
    def test_bayes(self):
        self.assertAlmostEqual(dt.bayes_accuracy(), 0.8849, places=4)
        self.assertAlmostEqual(dt.bayes_rule_test_accuracy(), 0.8985, places=4)

    @reference_numbers
    def test_table(self):
        want = {"none": (4.985, 0.8049, 0.0485), "wd": (0.975, 0.8250, 0.0366),
                "dropout": (3.342, 0.8133, 0.0469), "augment": (0.306, 0.8874, 0.0108)}
        got = dt.regularization_table()
        for k, (loss, acc, sd) in want.items():
            self.assertAlmostEqual(got[k][0], loss, places=3, msg=k)
            self.assertAlmostEqual(got[k][1], acc, places=4, msg=k)
            self.assertAlmostEqual(got[k][2], sd, places=4, msg=k)


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestMixedPrecision(unittest.TestCase):
    def test_limits(self):
        f = dt.fp16_limits()
        self.assertEqual(f["fp16_1e-8"], 0.0)
        self.assertAlmostEqual(f["fp16_smallest"], 5.96e-8, places=10)
        self.assertAlmostEqual(f["fp16_scaled"], 1.0252e-5, places=9)
        self.assertAlmostEqual(f["bf16_1e-8"], 1.0012e-8, places=12)

    def test_accumulation(self):
        self.assertEqual(dt.accumulate_updates(torch.float16), 1.0)
        self.assertEqual(dt.accumulate_updates(torch.bfloat16), 1.0)
        self.assertAlmostEqual(dt.accumulate_updates(torch.float32), 1.1000, places=4)

    def test_amp(self):
        self.assertAlmostEqual(dt.amp_train(), 0.0806, places=4)


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestDiagnosis(unittest.TestCase):
    def test_lr_sweep(self):
        want = {1e-3: 0.6850, 1e-2: 0.6743, 1e-1: 0.5269, 0.5: 0.0800, 1.0: 0.0335, 3.0: 0.0164, 10.0: 0.9540}
        got = dt.lr_sweep()
        for lr, w in want.items():
            self.assertAlmostEqual(got[lr], w, places=4, msg=lr)

    def test_dead_units(self):
        self.assertEqual(dt.dead_relu_fraction(0.5, steps=0), 6 / 16)
        self.assertEqual(dt.dead_relu_fraction(3.0), 6 / 16)
        self.assertEqual(dt.dead_relu_fraction(10.0), 1.0)

    def test_dead_network_constant_floor(self):
        """With every ReLU dead only the output bias learns: the loss cannot go below a constant prediction."""
        from aiguide import neural_nets
        _, y = neural_nets.circles()
        q = float(y.mean())
        self.assertAlmostEqual(100 * q, 55.25, places=6)
        floor = -(q * math.log(q) + (1 - q) * math.log(1 - q))
        self.assertAlmostEqual(floor, 0.688, places=3)
        self.assertGreater(dt.lr_sweep(lrs=(10.0,))[10.0], floor)


if __name__ == "__main__":
    unittest.main()
