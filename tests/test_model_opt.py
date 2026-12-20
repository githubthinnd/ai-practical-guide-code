"""Reproduce every number printed in the chapter "Model Optimization for Performance and Cost" (numpy 2.3.4, torch 2.15.0
in code/.venv). Wall-clock measurements are in test_model_opt_timing.py."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from aiguide import model_opt as M_raw
    from aiguide.memo import memo_module
    M = memo_module(M_raw, skip=("fusion_timing",))      # trained models and experiments cached, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF4 = 0.000051
HALF3 = 0.00051


def excess(loss, H):
    return loss - H


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestWorkedExamples(unittest.TestCase):
    def test_int8(self):
        w = torch.tensor([0.42, -1.30, 0.08, 0.95, -0.31], dtype=torch.float64)
        q, s = M_raw.quantize(w, 8)
        self.assertEqual(q.tolist(), [41, -127, 8, 93, -30])
        self.assertAlmostEqual(s.item(), 1.30 / 127)
        self.assertAlmostEqual(s.item(), 0.0102362, places=7)
        for got, want in zip((w / s).tolist(), (41.031, -127, 7.815, 92.808, -30.285)):
            self.assertAlmostEqual(got, want, delta=0.0006)
        deq = (q * s).tolist()
        for got, want in zip(deq, (0.419685, -1.3, 0.081890, 0.951969, -0.307087)):
            self.assertAlmostEqual(got, want, places=6)
        err = [round(d, 6) - x for d, x in zip((0.419685, -1.3, 0.081890, 0.951969, -0.307087), w.tolist())]
        for got, want in zip(err, (-0.000315, 0, 0.001890, 0.001969, 0.002913)):
            self.assertAlmostEqual(got, want, places=9)
        mse_printed = sum(e * e for e in (0.000315, 0, 0.001890, 0.001969, 0.002913)) / 5
        self.assertAlmostEqual(mse_printed, 3.21e-6, delta=0.0051e-6)
        self.assertAlmostEqual(((q * s - w) ** 2).mean().item(), 3.21e-6, delta=0.0051e-6)
        self.assertAlmostEqual(s.item() ** 2 / 12, 8.73e-6, delta=0.0051e-6)
        self.assertAlmostEqual(s.item() / 2, 0.005118, places=6)
        self.assertTrue(all(abs(e) <= s.item() / 2 for e in (q * s - w).tolist()))
        q4, s4 = M_raw.quantize(w, 4)
        self.assertAlmostEqual(s4.item(), 0.185714, places=6)
        self.assertEqual(q4[2].item(), 0)

    def test_distill_example(self):
        t = torch.tensor([2.0, 1.0, -1.0], dtype=torch.float64)
        st = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
        for got, want in zip(F.softmax(t, -1).tolist(), (0.705385, 0.259496, 0.035119)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(math.e + math.exp(0.5) + math.exp(-0.5), 4.973534, places=6)
        pt = F.softmax(t / 2, -1)
        for got, want in zip(pt.tolist(), (0.546549, 0.331499, 0.121952)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(2 * math.exp(0.5) + 1, 4.297443, places=6)
        ps = F.softmax(st / 2, -1)
        for got, want in zip(ps.tolist(), (0.383652, 0.383652, 0.232697)):
            self.assertAlmostEqual(got, want, places=6)
        terms = (pt * (pt / ps).log()).tolist()
        for got, want in zip(terms, (0.193418, -0.048435, -0.078794)):
            self.assertAlmostEqual(got, want, delta=0.00000051)
        self.assertAlmostEqual(0.193418 - 0.048435 - 0.078794, 0.06619, delta=0.0000051)
        kl = sum(terms)
        self.assertAlmostEqual(kl, 0.06619, delta=0.0000051)
        self.assertAlmostEqual(4 * 0.06619, 0.2648, delta=HALF4)
        self.assertAlmostEqual(4 * kl, 0.2648, delta=HALF4)
        # the chapter's loss with alpha = 1 equals T^2 KL (batchmean over one row)
        loss = M_raw.distill_loss(st[None], t[None], torch.tensor([0]), T=2.0, alpha=1.0)
        self.assertAlmostEqual(loss.item(), 4 * kl, places=9)
        p1 = F.softmax(t, -1).tolist()
        self.assertAlmostEqual(p1[1] / p1[2], 7.39, delta=0.0051)
        p2 = pt.tolist()
        self.assertAlmostEqual(p2[1] / p2[2], 2.72, delta=0.0051)

    def test_prefix_example(self):
        no = M_raw.prompt_cost(2000, 200, 300, 3, 15, 0.1, False)
        yes = M_raw.prompt_cost(2000, 200, 300, 3, 15, 0.1, True)
        self.assertAlmostEqual(no, 11100)
        self.assertAlmostEqual(yes, 5700)
        self.assertAlmostEqual(100 * (no - yes) / no, 48.6, delta=0.051)
        self.assertAlmostEqual(100 * 4500 / 5700, 78.9, delta=0.051)
        full, part = M_raw.prefill_seconds(6.7e9, 2200), M_raw.prefill_seconds(6.7e9, 200)
        self.assertAlmostEqual(full, 0.0983, delta=HALF4)
        self.assertAlmostEqual(part, 0.00893, delta=0.0000051)
        self.assertAlmostEqual(full / part, 11, delta=0.051)

    def test_memory_table(self):
        rows = {(16, None): (13.4, 6.7), (8, None): (6.7, 3.35), (4, None): (3.35, 1.675), (4, 128): (3.455, 1.727)}
        for (bits, group), (gb, ms) in rows.items():
            b = M_raw.weight_bytes(6.7e9, bits, group)
            self.assertAlmostEqual(b / 1e9, gb, delta=0.00051)
            self.assertAlmostEqual(M_raw.decode_ms(6.7e9, b / 6.7e9), ms, delta=0.00051)
        self.assertAlmostEqual(M_raw.weight_bytes(1, 4, 128), 0.515625)
        self.assertAlmostEqual(100 * (2 / 128) / 0.5, 3.125)
        self.assertAlmostEqual(M_raw.csr_bytes_per_weight(0.5), 3.0)
        self.assertAlmostEqual(M_raw.csr_bytes_per_weight(1 / 3), 2.0)

    def test_n_m_mask_and_global_mask(self):
        w = torch.tensor([[0.1, -0.5, 0.3, 0.2, 0.9, -0.8, 0.05, 0.0]])
        self.assertEqual(M_raw.n_m_mask(w).int().tolist(), [[0, 1, 1, 0, 1, 1, 0, 0]])
        masks = M_raw.magnitude_masks([w], 0.5)
        self.assertEqual(int(masks[0].sum()), 4)

    def test_fusion_bytes(self):
        b = M_raw.fusion_bytes(2 ** 24)
        self.assertEqual(b["ops"], 9)
        self.assertEqual(sum(r + 1 for _, r in M_raw.GELU_OPS), 21)
        self.assertAlmostEqual(b["ratio"], 10.5)
        x = torch.randn(1000, generator=torch.Generator().manual_seed(0))
        self.assertLess(float((M_raw.gelu_unfused(x) - F.gelu(x, approximate="tanh")).abs().max()), 1e-6)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestQuantization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = M.quantization_table((8, 6, 4, 3, 2))
        cls.H = cls.t["H"]

    def test_setup(self):
        self.assertAlmostEqual(self.H, 1.2782, delta=HALF4)
        self.assertAlmostEqual(self.t["fp32"], 1.2804, delta=HALF4)
        self.assertAlmostEqual(excess(self.t["fp32"], self.H), 0.0023, delta=HALF4)
        self.assertEqual(self.t["params"], 105216)
        self.assertEqual(self.t["matrix_params"], 98304)

    @reference_numbers
    def test_table(self):
        expect = {8: (0.0023, 0.0023, 1.690e-6, 1.697e-6), 6: (0.0028, 0.0023, 2.847e-5, 2.848e-5),
                  4: (0.0102, 0.0033, 5.161e-4, 5.586e-4), 3: (0.2696, 0.0095, 2.078e-3, 3.042e-3),
                  2: (1.1058, 0.2910, 5.902e-3, 2.737e-2)}
        for b, (tensor, row, mse, pred) in expect.items():
            with self.subTest(bits=b):
                self.assertAlmostEqual(excess(self.t[(b, False)]["loss"], self.H), tensor, delta=HALF4)
                self.assertAlmostEqual(excess(self.t[(b, True)]["loss"], self.H), row, delta=HALF4)
                self.assertAlmostEqual(self.t[(b, False)]["mse"] / mse, 1, delta=0.0006 / 1.69)
                self.assertAlmostEqual(self.t[(b, False)]["pred_mse"] / pred, 1, delta=0.0006 / 1.69)
        for b in (8, 6):
            r = self.t[(b, False)]
            self.assertLess(abs(r["mse"] / r["pred_mse"] - 1), 0.01)
        self.assertAlmostEqual(self.t[(2, False)]["pred_mse"] / self.t[(2, False)]["mse"], 4.64, delta=0.0051)

    @reference_numbers
    def test_outlier(self):
        o = M.outlier_experiment()
        H = self.H
        self.assertAlmostEqual(o["outlier_from"], 0.534, delta=HALF3)
        self.assertAlmostEqual(o["outlier_to"], 10.672, delta=HALF3)
        self.assertAlmostEqual(excess(o["fp32_outlier"], H), 0.0394, delta=HALF4)
        for key, want in {(8, False): 0.0401, (8, True): 0.0402, (4, True): 0.0421}.items():
            self.assertAlmostEqual(excess(o[key], H), want, delta=HALF4)
        self.assertAlmostEqual(excess(o[(4, False)], H), 1.894, delta=HALF3)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestPruning(unittest.TestCase):
    @reference_numbers
    def test_table(self):
        p = M.pruning_table()
        H = p["H"]
        self.assertAlmostEqual(excess(p["dense_finetuned"], H), 0.0018, delta=HALF4)
        expect = {("global", 0.3): (0.7, 0.0023, 0.0018), ("global", 0.5): (0.5, 0.0052, 0.0024),
                  ("global", 0.7): (0.3, 0.0338, 0.0065), ("global", 0.9): (0.1, 0.5159, 0.1872),
                  ("2:4", 0.5): (0.5, 0.0223, 0.0050)}
        for key, (kept, before, after) in expect.items():
            with self.subTest(key):
                self.assertAlmostEqual(p[key]["kept"], kept, delta=0.0001)
                self.assertAlmostEqual(excess(p[key]["before"], H), before, delta=HALF4)
                self.assertAlmostEqual(excess(p[key]["after"], H), after, delta=HALF4)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestDistillation(unittest.TestCase):
    @reference_numbers
    def test_table(self):
        d = M.distillation_table()
        H = d["H"]
        self.assertEqual(d["student_params"], 28032)
        self.assertAlmostEqual(d["teacher_params"] / d["student_params"], 3.75, delta=0.0051)
        expect = {
            (2 ** 14, "hard"): (0.0657, 0.0532, 0.0753), (2 ** 14, "kd_t1"): (0.0111, 0.0091, 0.0132),
            (2 ** 14, "kd_t2"): (0.0214, 0.0150, 0.0293), (2 ** 14, "source"): (0.0084, 0.0063, 0.0100),
            (2 ** 16, "hard"): (0.0558, 0.0431, 0.0687), (2 ** 16, "kd_t1"): (0.0084, 0.0068, 0.0106),
            (2 ** 16, "kd_t2"): (0.0151, 0.0122, 0.0194), (2 ** 16, "source"): (0.0046, 0.0029, 0.0067),
            (1024000, "hard"): (0.0507, 0.0484, 0.0546)}
        for key, (mean, lo, hi) in expect.items():
            v = [x - H for x in d[key]]
            with self.subTest(key):
                self.assertAlmostEqual(float(np.mean(v)), mean, delta=HALF4)
                self.assertAlmostEqual(min(v), lo, delta=HALF4)
                self.assertAlmostEqual(max(v), hi, delta=HALF4)
        self.assertAlmostEqual(0.0657 / 0.0111, 5.92, delta=0.0051)
        self.assertAlmostEqual(0.0111 - 0.0084, 0.0027, places=9)
        self.assertAlmostEqual(0.0657 - 0.0507, 0.0150, places=9)            # share of the gap due to overfitting
        self.assertAlmostEqual(0.0657 - 0.0111, 0.0546, places=9)


@unittest.skipUnless(HAVE, "needs numpy")
class TestCache(unittest.TestCase):
    def test_table(self):
        c = M.cache_table()
        self.assertAlmostEqual(c["exact_closed"], 0.791, delta=HALF3)
        self.assertAlmostEqual(c["intent_bound"], 0.980, delta=HALF3)
        expect = {"exact": (0.7922, 0.0, 4155, 0.2078), 0.9: (0.9061, 0.00002, 1878, 0.0943),
                  0.85: (0.9768, 0.00077, 463, 0.0385), 0.8: (0.9804, 0.00607, 392, 0.1409),
                  0.75: (0.9822, 0.03440, 357, 0.7058)}
        for key, (hit, wrong, stored, cost) in expect.items():
            r = c[key]
            with self.subTest(key):
                self.assertAlmostEqual(r["hit"], hit, delta=HALF4)
                self.assertAlmostEqual(r["wrong"], wrong, delta=0.0000051)
                self.assertAlmostEqual(r["stored"], stored, delta=0.51)
                self.assertAlmostEqual(M_raw.cache_cost(r, 1, 20), cost, delta=HALF4)
                # every wrong answer comes from a confusable pair
                self.assertAlmostEqual(r["wrong_paired"], r["wrong"] * 20000, places=6)
        self.assertAlmostEqual(c["exact"]["hit"], 0.792, delta=HALF3)
        costs = {k: M_raw.cache_cost(c[k], 1, 20) for k in expect}
        self.assertEqual(min(costs, key=costs.get), 0.85)
        self.assertAlmostEqual(0.0344 / 0.00077, 44.7, delta=0.051)
        self.assertAlmostEqual(4155 / 463, 8.97, delta=0.0051)

    def test_world(self):
        w = M.cache_world_cosines()
        self.assertAlmostEqual(w["same_intent"], 0.89, delta=0.0051)
        self.assertAlmostEqual(w["paired"], 0.80, delta=0.0051)


if __name__ == "__main__":
    unittest.main()
