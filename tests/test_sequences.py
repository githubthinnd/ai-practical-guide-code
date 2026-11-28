"""Reproduce every number printed in the chapter "Sequence Models: RNN, LSTM and seq2seq" (torch 2.15.0, CPU, one thread)."""
import math
import unittest
from aiguide.refplatform import reference_numbers

# Measures wall-clock time: tools/run_tests.py runs this module alone, never next to other tests.
EXCLUSIVE = True

try:
    import torch
    from torch import nn
    from aiguide import sequences as S
    from aiguide.memo import memo_module
    S = memo_module(S, skip=('sequential_timing',))   # expensive experiments cached on disk, see aiguide/memo.py
except ImportError:                                  # pragma: no cover
    S = None


def _needs_torch():
    if S is None:
        raise unittest.SkipTest("torch not installed; run `make venv`")


class TestAutoregressive(unittest.TestCase):
    def setUp(self):
        _needs_torch()

    def test_ar1_by_hand(self):
        self.assertAlmostEqual(0.8 * 2, 1.6)
        self.assertAlmostEqual(1 / (1 - 0.64), 2.7778, places=4)
        self.assertAlmostEqual(1 - 1 / 2.7778, 0.64, places=4)

    def test_ar1_simulation(self):
        r = S.ar1_experiment()
        self.assertAlmostEqual(r["phi_hat"], 0.7948, places=4)
        self.assertAlmostEqual(r["mse_fit"], 0.9810, places=4)
        self.assertAlmostEqual(r["mse_true"], 0.9809, places=4)
        self.assertAlmostEqual(r["mse_mean"], 2.7562, places=4)
        self.assertAlmostEqual(r["var"], 2.7778, places=4)

    def test_exercise_c1(self):
        phi, sigma = -0.5, 2.0
        self.assertAlmostEqual(sigma ** 2 / (1 - phi ** 2), 5.3333, places=4)
        self.assertAlmostEqual(phi * 3, -1.5)
        self.assertAlmostEqual(phi ** 2, 0.25)


class TestRNN(unittest.TestCase):
    def setUp(self):
        _needs_torch()

    def test_scalar_rnn_and_bptt(self):
        hs, factors = S.scalar_rnn([1, 0, -1], 0.5, 1.0)
        for got, want in zip(hs, [0.761594, 0.363399, -0.674144]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(0.5 * 0.761594, 0.380797, places=6)
        self.assertAlmostEqual(0.5 * 0.363399 - 1, -0.818300, places=6)
        self.assertAlmostEqual(factors[1], 0.433970, places=6)
        self.assertAlmostEqual(factors[2], 0.272765, places=6)
        self.assertAlmostEqual(0.272765 * 0.433970, 0.118372, places=6)
        self.assertAlmostEqual(1 / 0.118372, 8.45, places=2)
        self.assertAlmostEqual(math.log10(0.35 ** 29), math.log10(6e-14), delta=0.05)

    def test_exercise_c2(self):
        hs, factors = S.scalar_rnn([1, 0, -1], 1.5, 1.0)
        for got, want in zip(hs, [0.761594, 0.815218, 0.219210]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(factors[2] * factors[1], 0.718430, places=6)

    def test_loop_matches_nn_rnn(self):
        torch.manual_seed(0)
        rnn = nn.RNN(3, 5)
        x = torch.randn(7, 3)
        ref, _ = rnn(x)
        W, U = rnn.weight_hh_l0.detach(), rnn.weight_ih_l0.detach()
        b = (rnn.bias_hh_l0 + rnn.bias_ih_l0).detach()
        mine = S.rnn_forward(x, W, U, b, torch.zeros(5))
        self.assertLess((mine - ref.detach()).abs().max().item(), 1e-6)

    def test_param_counts(self):
        self.assertEqual(S.param_counts(4, 16), {"rnn": 352, "gru": 1056, "lstm": 1408})
        self.assertEqual(16 * (16 + 4) + 2 * 16, 352)
        self.assertEqual(S.param_counts(32, 64)["gru"], 18816)

    def test_gradient_ratio_at_init(self):
        self.assertAlmostEqual(S.gradient_ratio("rnn", 10), 2.76e-3, delta=5e-6)
        self.assertAlmostEqual(S.gradient_ratio("rnn", 30) / 8.71e-10, 1.0, delta=0.001)
        self.assertEqual(S.gradient_ratio("rnn", 100), 0.0)

    @reference_numbers
    def test_latch(self):
        r = S.latch_analysis()
        self.assertEqual(r["acc"], 1.0)
        self.assertAlmostEqual(r["radius_before"], 0.532, places=3)
        self.assertAlmostEqual(r["radius_after"], 2.808, places=3)
        self.assertAlmostEqual(r["corr"], 0.99999, places=5)
        self.assertAlmostEqual(r["saturated"], 0.674, places=3)


class TestGating(unittest.TestCase):
    table = None

    def setUp(self):
        _needs_torch()

    @classmethod
    def recall(cls):
        if cls.table is None:
            cls.table = S.recall_table()
        return cls.table

    def test_lstm_step(self):
        r = S.lstm_scalar_step([0.5, 2.0, 1.0, 0.0], 0.8)
        for k, want in {"i": 0.622459, "f": 0.880797, "g": 0.761594, "o": 0.5, "c": 1.178699, "h": 0.413520}.items():
            self.assertAlmostEqual(r[k], want, places=6)
        self.assertAlmostEqual(0.880797 * 0.8, 0.704638, places=6)
        self.assertAlmostEqual(0.622459 * 0.761594, 0.474061, places=6)
        self.assertAlmostEqual(0.704638 + 0.474061, 1.178699, places=6)
        self.assertAlmostEqual(0.880797 ** 29, 0.025, places=3)
        self.assertAlmostEqual(0.5 ** 29, 1.9e-9, delta=5e-11)

    def test_lstm_cell_matches_nn_lstm(self):
        torch.manual_seed(0)
        lstm = nn.LSTM(3, 4)
        x = torch.randn(6, 3)
        ref, _ = lstm(x)
        W, U = lstm.weight_hh_l0.detach(), lstm.weight_ih_l0.detach()
        b = (lstm.bias_hh_l0 + lstm.bias_ih_l0).detach()
        h, c = torch.zeros(4), torch.zeros(4)
        for t in range(6):
            h, c = S.lstm_cell(x[t], h, c, W, U, b)
            self.assertLess((h - ref[t].detach()).abs().max().item(), 1e-6)

    def test_gate_bias_is_set(self):
        net = S.RecallNet("lstm", gate_bias=3.0)
        b = net.rnn.bias_ih_l0 + net.rnn.bias_hh_l0
        self.assertTrue(torch.allclose(b[16:32], torch.full((16,), 3.0)))
        self.assertTrue(torch.allclose(b[:16], torch.zeros(16)))

    def test_factor_table(self):
        expected = {0: (0.5000, "1.95e-03", "1.86e-09", "1.58e-30"), 1: (0.7311, "5.96e-02", "1.13e-04", "3.40e-14"),
                    3: (0.9526, "6.46e-01", "2.44e-01", "8.15e-03"), 5: (0.9933, "9.41e-01", "8.23e-01", "5.14e-01")}
        for b, (sig, *factors) in expected.items():
            self.assertAlmostEqual(S.sigmoid(b), sig, places=4)
            self.assertEqual([f"{S.sigmoid(b) ** (T - 1):.2e}" for T in S.RECALL_T], factors)

    @reference_numbers
    def test_recall_table(self):
        expected = {
            ("rnn", None): [(1.0, 1.0), (1.0, 1.0), (0.477, 0.511)],
            ("gru", None): [(1.0, 1.0), (0.505, 0.502), (0.463, 0.507)],
            ("gru", 3.0): [(1.0, 1.0), (1.0, 1.0), (1.0, 1.0)],
            ("lstm", 0.0): [(1.0, 1.0), (0.505, 0.502), (0.463, 0.511)],
            ("lstm", 1.0): [(1.0, 1.0), (0.505, 0.502), (0.463, 0.507)],
            ("lstm", 3.0): [(1.0, 1.0), (1.0, 1.0), (0.463, 0.489)],
            ("lstm", 5.0): [(1.0, 1.0), (1.0, 1.0), (1.0, 0.489)],
        }
        table = self.recall()
        for (kind, gb), rows in expected.items():
            for T, want in zip(S.RECALL_T, rows):
                got = table[(kind, gb, T)]
                for g, w in zip(got, want):
                    self.assertAlmostEqual(g, w, delta=5e-4, msg=f"{kind} {gb} T={T}")


class TestSeq2Seq(unittest.TestCase):
    table = None

    def setUp(self):
        _needs_torch()

    @classmethod
    def reverse(cls):
        if cls.table is None:
            cls.table = S.reverse_table()
        return cls.table

    def test_teacher_forcing_by_hand(self):
        self.assertAlmostEqual(0.7 * 0.5 * 0.9, 0.315)
        for p, want in ((0.7, 0.356675), (0.5, 0.693147), (0.9, 0.105361)):
            self.assertAlmostEqual(-math.log(p), want, places=6)
        self.assertAlmostEqual((0.356675 + 0.693147 + 0.105361) / 3, 0.385061, places=6)
        self.assertAlmostEqual(3 * 0.385061, -math.log(0.315), places=5)
        self.assertAlmostEqual(0.693147 / 1.155183, 0.60, places=2)
        self.assertAlmostEqual(20 * math.log2(10), 66.4, places=1)

    def test_teacher_forcing_loss_function(self):
        torch.manual_seed(0)
        model = S.Seq2Seq(attention=False)
        x, y = S.reverse_batch(4, 6, torch.Generator().manual_seed(0))
        loss = S.teacher_forcing_loss(model, x, y, S.BOS)
        self.assertAlmostEqual(loss.item(), math.log(10), delta=0.1)     # untrained: about ln 10

    def test_attention_by_hand(self):
        d = torch.float64
        alpha, ctx = S.additive_attention(torch.tensor([0.5], dtype=d), torch.tensor([[-0.5], [0.5], [1.0]], dtype=d),
                                          torch.tensor([[1.0]], dtype=d), torch.tensor([[2.0]], dtype=d),
                                          torch.tensor([1.5], dtype=d))
        e = [1.5 * math.tanh(0.5 + 2 * h) for h in (-0.5, 0.5, 1.0)]
        for got, want in zip(e, [-0.693176, 1.357722, 1.479921]):
            self.assertAlmostEqual(got, want, places=6)
        terms = [math.exp(v) for v in e]
        for got, want in zip(terms, [0.499986, 3.887329, 4.392601]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(0.499986 + 3.887329 + 4.392601, 8.779916, places=6)
        for got, want in zip(alpha.tolist(), [0.056947, 0.442752, 0.500301]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(ctx.item(), 0.693204, places=6)
        self.assertAlmostEqual(0.056947 * -0.5 + 0.442752 * 0.5 + 0.500301, 0.693204, delta=1e-6)
        self.assertAlmostEqual(0.056947 + 0.442752 + 0.500301, 1.0, places=6)
        self.assertAlmostEqual(0.442752 + 0.500301, 0.94, places=2)

    def test_exercise_c3(self):
        alpha, ctx = S.additive_attention(torch.tensor([-1.0]), torch.tensor([[-0.5], [0.5], [1.0]]),
                                          torch.tensor([[1.0]]), torch.tensor([[2.0]]), torch.tensor([1.5]))
        self.assertEqual(int(alpha.argmax()), 2)
        self.assertAlmostEqual(ctx.item(), 0.804737, places=5)

    @reference_numbers
    def test_reverse_table(self):
        expected = {
            (False, 5): (0.999, 0.998), (False, 10): (0.862, 0.502), (False, 15): (0.590, 0.016),
            (False, 20): (0.409, 0.000), (False, 30): (0.274, 0.000),
            (True, 5): (0.994, 0.985, 0.976), (True, 10): (0.974, 0.933, 0.937), (True, 15): (0.935, 0.847, 0.887),
            (True, 20): (0.893, 0.765, 0.842), (True, 30): (0.796, 0.524, 0.724),
        }
        table = self.reverse()
        for key, want in expected.items():
            got = table[key]
            keys = ("token", "sequence", "after")[:len(want)]
            for k, w in zip(keys, want):
                self.assertAlmostEqual(got[k], w, delta=5e-4, msg=f"{key} {k}")
        self.assertAlmostEqual(table[(True, 10)]["mirror"], 0.111, delta=5e-4)


class TestCost(unittest.TestCase):
    def setUp(self):
        _needs_torch()

    def test_flops_ratio(self):
        for n, ratio in ((128, 2), (512, 8), (2048, 32)):
            f = S.flops_per_layer(n, 128)
            self.assertEqual(f["attention"] / f["recurrent"], ratio)

    def test_sequential_layer_is_slower_per_operation(self):
        t = S.sequential_timing(2048)
        f = S.flops_per_layer(2048, 128)
        # machine independent claim: the time ratio exceeds the FLOP ratio many times over
        self.assertGreater((t["gru"] / t["attention"]) / (f["recurrent"] / f["attention"]), 10)


if __name__ == "__main__":
    unittest.main()
