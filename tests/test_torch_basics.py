"""Reproduce every number printed in the chapter "Deep learning programming with PyTorch"."""
import unittest

try:
    import torch
    from aiguide import torch_basics as tb
except ImportError:                          # torch is in the `dl` extra; run `make venv`
    torch = None


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestTensors(unittest.TestCase):
    def test_dtypes(self):
        t = tb.dtype_table()
        self.assertEqual(t["float32"][0], 2.0 ** -23)
        self.assertEqual(t["float16"][0], 2.0 ** -10)
        self.assertEqual(t["bfloat16"][0], 2.0 ** -7)
        self.assertEqual(t["float16"][1], 65504.0)
        self.assertEqual([t[k][2] for k in ("float32", "float16", "bfloat16")], [4, 2, 2])
        self.assertAlmostEqual(2.0 ** -23, 1.192093e-7, places=12)

    def test_memory(self):
        self.assertEqual(tb.tensor_megabytes((4096, 4096), torch.float32), 64.0)
        self.assertEqual(tb.tensor_megabytes((4096, 4096), torch.bfloat16), 32.0)

    def test_rounding(self):
        self.assertEqual(tb.add_small(torch.float32), 1.00390625)
        self.assertEqual(tb.add_small(torch.float16), 1.00390625)
        self.assertEqual(tb.add_small(torch.bfloat16), 1.0)

    def test_strides(self):
        x = torch.arange(12.0).reshape(3, 4)
        self.assertEqual(x.stride(), (4, 1))
        self.assertEqual(x.t().stride(), (1, 4))
        self.assertFalse(x.t().is_contiguous())
        self.assertEqual(x.t().contiguous().stride(), (3, 1))
        self.assertEqual(x.t().data_ptr(), x.data_ptr())       # a view shares memory


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestAutograd(unittest.TestCase):
    def test_matches_hand_example(self):
        loss, gW1, gw2, fn = tb.hand_example_grads()
        self.assertAlmostEqual(loss, 0.575939, places=6)
        want = [[-0.30648, -0.61295], [0.21891, 0.43782]]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(gW1[i, j].item(), want[i][j], places=5)
        self.assertAlmostEqual(gw2[0].item(), -0.218912, places=6)
        self.assertAlmostEqual(gw2[1].item(), -0.262694, places=6)
        self.assertEqual(fn, "AddBackward0")

    def test_accumulation(self):
        self.assertEqual(tb.accumulation_demo(), (6.0, 12.0))

    def test_gradcheck(self):
        self.assertTrue(tb.gradcheck_two_layer())


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestModulesAndData(unittest.TestCase):
    def test_param_count(self):
        self.assertEqual(tb.count_params(tb.mlp([784, 128, 10])), 101770)

    def test_default_init(self):
        self.assertAlmostEqual(tb.default_init_std(784, 128), 0.020588, places=6)
        self.assertAlmostEqual((1 / 784) ** 0.5 / 3 ** 0.5, 0.020620, places=6)
        self.assertAlmostEqual((2 / 784) ** 0.5, 0.050508, places=6)

    def test_batches(self):
        sizes = tb.batch_sizes(1000, 64, False)
        self.assertEqual((len(sizes), sizes[-1]), (16, 40))
        self.assertEqual(len(tb.batch_sizes(1000, 64, True)), 15)

    def test_shuffling_is_seeded(self):
        self.assertEqual(tb.first_batch(10, 4, 0), [3, 7, 5, 2])
        self.assertEqual(tb.first_batch(10, 4, 0), tb.first_batch(10, 4, 0))
        self.assertEqual(tb.first_batch(10, 4, 1), [4, 6, 9, 2])


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestTrainingLoop(unittest.TestCase):
    def test_torch_equals_numpy(self):
        th, nh = tb.circles_torch_vs_numpy()
        for (t1, a), (t2, b) in zip(th, nh):
            self.assertEqual(t1, t2)
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(th[0][1], 0.619603, places=6)
        self.assertAlmostEqual(th[-1][1], 0.007812, places=6)

    def test_dropout(self):
        zeros, values, mean, eval_identity = tb.dropout_demo()
        self.assertAlmostEqual(zeros, 0.5046, places=4)
        self.assertEqual(values, [0.0, 2.0])
        self.assertAlmostEqual(mean, 0.9908, places=4)
        self.assertTrue(eval_identity)

    def test_checkpoint(self):
        self.assertEqual(tb.checkpoint_roundtrip(), 0.0)

    def test_early_stopping(self):
        self.assertEqual(tb.early_stopping(tb.VAL_LOSSES, 3), (8, 5))


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestDebugging(unittest.TestCase):
    def test_overfit_one_batch(self):
        first, last = tb.overfit_one_batch()
        self.assertAlmostEqual(first, 0.7002, places=4)
        self.assertLess(last, 0.001)
        self.assertAlmostEqual(last, 0.000484, places=6)

    def test_zero_grad_on_quadratic(self):
        good, bad = tb.quadratic_zero_grad()
        self.assertAlmostEqual(good[-1], 0.9 ** 100, places=9)
        self.assertAlmostEqual(0.9 ** 100, 2.6561e-5, places=9)
        for got, want in zip(bad[:4], [1.0, 0.9, 0.71, 0.449]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertGreater(max(abs(v) for v in bad[50:]), 1.0)
        self.assertAlmostEqual(bad[-1], 0.889297, places=5)

    def test_zero_grad_on_circles(self):
        good, bad = tb.zero_grad_bug()
        self.assertAlmostEqual(good, 0.446089, places=5)
        self.assertAlmostEqual(bad, 0.004802, places=5)


@unittest.skipIf(torch is None, "torch not installed; run `make venv`")
class TestReproducibility(unittest.TestCase):
    def test_seed(self):
        self.assertEqual(tb.run_once(0), tb.run_once(0))
        self.assertAlmostEqual(tb.run_once(0), 0.653632, places=6)
        self.assertAlmostEqual(tb.run_once(1), 0.622959, places=6)


if __name__ == "__main__":
    unittest.main()
