"""Reproduce every number printed in the chapter "Large-Scale Inference Infrastructure" (numpy 2.3.4 in code/.venv)."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np  # noqa: F401
    from aiguide import infra as I_raw
    from aiguide.memo import memo_module
    I = memo_module(I_raw)                      # the scheduler simulation is cached, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF3 = 0.00051
HALF4 = 0.000051


@unittest.skipUnless(HAVE, "needs numpy")
class TestPagedMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = I.memory_table()

    def test_capacity(self):
        self.assertEqual(I_raw.KV_PER_TOKEN, 524288)
        self.assertEqual(self.m["capacity"], 127029)
        self.assertEqual(self.m["contig_max_batch"], 62)
        self.assertAlmostEqual((80e9 - 1.34e10) / 524288, 127029.4, delta=0.051)
        self.assertEqual(127029 // 2048, 62)
        self.assertAlmostEqual(self.m["mean_len"], 541.5, delta=0.051)

    def test_waste(self):
        for b, (sim, closed) in {8: (3.46, 3.5), 16: (7.46, 7.5), 32: (15.48, 15.5), 128: (63.54, 63.5)}.items():
            self.assertAlmostEqual(self.m["waste"][b][0], sim, delta=0.0051)
            self.assertAlmostEqual(self.m["waste"][b][1], closed)
        self.assertAlmostEqual(2048 - 541.5, 1506.5)

    def test_scheduler(self):
        c, p, w = self.m["contiguous"], self.m["paged"], self.m["paged_wm"]
        self.assertEqual(c["batch"], 62.0)
        self.assertAlmostEqual(c["used"], 0.262, delta=HALF3)
        self.assertAlmostEqual(c["tpot_ms"], 15.44, delta=0.0051)
        self.assertAlmostEqual(c["tokens_per_s"], 4016, delta=0.51)
        self.assertAlmostEqual(p["batch"], 236.2, delta=0.051)
        self.assertAlmostEqual(p["used"], 0.981, delta=HALF3)
        self.assertEqual(p["preemptions"], 4773)
        self.assertAlmostEqual(p["tpot_ms"], 39.36, delta=0.0051)
        self.assertAlmostEqual(p["recompute_ms"], 10.86, delta=0.0051)
        self.assertAlmostEqual(p["tokens_per_s"], 4703, delta=0.51)
        self.assertAlmostEqual(w["batch"], 212.0, delta=0.051)
        self.assertAlmostEqual(w["used"], 0.886, delta=HALF3)
        self.assertEqual(w["preemptions"], 0)
        self.assertAlmostEqual(w["tpot_ms"], 36.22, delta=0.0051)
        self.assertAlmostEqual(w["tokens_per_s"], 5854, delta=0.51)
        self.assertAlmostEqual(w["tokens_per_s"] / c["tokens_per_s"], 1.46, delta=0.0051)
        self.assertAlmostEqual(p["batch"] / c["batch"], 3.81, delta=0.0051)

    def test_prefix_sharing(self):
        r = I_raw.prefix_sharing(1000, 200, 4)
        self.assertEqual((r["separate"], r["shared"]), (4800, 1824))
        self.assertAlmostEqual(r["saving"], 0.62)
        self.assertEqual(I_raw.blocks_needed(1000, 16), 63)
        self.assertEqual(1000 // 16 * 16, 992)
        self.assertEqual(4 * I_raw.blocks_needed(8 + 200, 16) * 16, 832)
        self.assertEqual(992 + 832, 1824)


@unittest.skipUnless(HAVE, "needs numpy")
class TestTensorParallel(unittest.TestCase):
    def test_table(self):
        t = I_raw.tp_table()
        expect = {2: (70.0, 35.0, 1.61, 36.61, 73.2), 4: (35.0, 17.5, 4.81, 22.31, 89.3), 8: (17.5, 8.75, 11.22, 19.97, 159.7)}
        for k, (gb, read, comm, total, gpu_ms) in expect.items():
            with self.subTest(t=k):
                self.assertAlmostEqual(t[k]["weights_gb"], gb)
                self.assertAlmostEqual(t[k]["read_ms"], read)
                self.assertAlmostEqual(t[k]["comm_ms"], comm, delta=0.0051)
                self.assertAlmostEqual(t[k]["total_ms"], total, delta=0.0051)
                self.assertAlmostEqual(t[k]["gpu_ms_per_token"], gpu_ms, delta=0.051)
        # printed steps for t = 4: 160 all-reduces, each 2 * 3 * 5 us + 2 * 3/4 * 16384 / 3e11 s
        ring = 2 * 3 * 5e-6 + 2 * 3 / 4 * 16384 / 3e11
        self.assertAlmostEqual(ring * 1e6, 30.08, delta=0.0051)
        self.assertAlmostEqual(160 * 30.08 / 1e3, 4.81, delta=0.0051)


@unittest.skipUnless(HAVE, "needs numpy")
class TestTokenCosts(unittest.TestCase):
    def test_input_output(self):
        r = I_raw.token_costs()
        self.assertEqual((r["slo"], r["memory"], r["batch"], r["binding"]), (161, 124, 124, "memory"))
        self.assertAlmostEqual(I_raw.prefill_seconds_per_token() * 1e6, 89.33, delta=0.0051)
        self.assertAlmostEqual(r["in_cost"], 0.0496, delta=HALF4)
        self.assertAlmostEqual(r["tpot_ms"], 39.99, delta=0.0051)
        self.assertAlmostEqual(r["out_tok_s"], 3101, delta=0.51)
        self.assertAlmostEqual(r["out_cost"], 0.179, delta=HALF3)
        self.assertAlmostEqual(r["ratio"], 3.61, delta=0.0051)
        g = I_raw.token_costs(kv_per_token=I_raw.KV_PER_TOKEN / 4)
        self.assertEqual((g["slo"], g["memory"], g["batch"]), (645, 496, 496))
        self.assertAlmostEqual(g["out_cost"], 0.0448, delta=HALF4)
        self.assertAlmostEqual(g["ratio"], 0.90, delta=0.0051)
        # printed steps
        self.assertAlmostEqual(2 * 6.7e9 / (3e14 * 0.5) * 1e6, 89.33, delta=0.0051)
        self.assertAlmostEqual(2 / 3600 * 89.33e-6 * 1e6, 0.0496, delta=HALF4)
        self.assertEqual(int((0.05 * 2e12 - 1.34e10) // (1024 * 524288)), 161)
        self.assertEqual(int((80e9 - 1.34e10) // (1024 * 524288)), 124)
        self.assertAlmostEqual((1.34e10 + 124 * 1024 * 524288) / 2e12 * 1e3, 39.99, delta=0.0051)
        self.assertAlmostEqual(124 / 0.03999, 3101, delta=0.51)
        self.assertAlmostEqual(2 / 3600 / 3101 * 1e6, 0.179, delta=HALF3)

    def test_by_batch(self):
        r = I_raw.cost_by_batch()
        for b, (ms, cost) in {1: (6.97, 3.87), 8: (8.85, 0.614), 32: (15.29, 0.265), 64: (23.88, 0.207)}.items():
            self.assertAlmostEqual(r[b]["tpot_ms"], ms, delta=0.0051)
            self.assertAlmostEqual(r[b]["cost"], cost, delta=0.0051 if b == 1 else HALF3)


@unittest.skipUnless(HAVE, "needs numpy")
class TestHardware(unittest.TestCase):
    def test_table(self):
        t = I_raw.hardware_table()
        expect = {"classify": {"G": 0.0996, "H": 0.0853, "L": 0.0603, "split": 0.0598},
                  "summary": {"G": 0.5127, "H": 0.4192, "L": 0.6141, "split": 0.3426},
                  "chat": {"G": 0.0589, "H": 0.0474, "L": 0.0838, "split": 0.0410}}
        for w, row in expect.items():
            for g, v in row.items():
                with self.subTest(w=w, g=g):
                    self.assertAlmostEqual(t[w][g]["per_1000"], v, delta=HALF4)
        best = {w: min(("G", "H", "L"), key=lambda g: t[w][g]["per_1000"]) for w in expect}
        self.assertEqual(best, {"classify": "L", "summary": "H", "chat": "H"})
        self.assertAlmostEqual(1 - 0.3426 / 0.4192, 0.183, delta=HALF3)
        # price per unit of compute and of bandwidth
        self.assertAlmostEqual(200 / 0.8, 250)
        self.assertAlmostEqual(700 / 4, 175)
        self.assertAlmostEqual(4.8 / 4, 1.2)
        self.assertAlmostEqual(0.6 / 0.8, 0.75)


@unittest.skipUnless(HAVE, "needs numpy")
class TestReliability(unittest.TestCase):
    def test_replicas(self):
        for n, p in {14: 0.7536, 15: 0.9647, 16: 0.9963, 17: 0.9997}.items():
            self.assertAlmostEqual(I_raw.availability_at_least(n, 14, 0.98), p, delta=HALF4)
        self.assertEqual(I_raw.replicas_for(14, 0.98, 0.999), 17)
        self.assertAlmostEqual(0.98 ** 14, 0.7536, delta=HALF4)

    @reference_numbers
    def test_retries(self):
        self.assertAlmostEqual(I_raw.expected_attempts(0.5, 3), 1.875)
        self.assertAlmostEqual(I_raw.expected_attempts(0.9, 3), 3.439)
        expect = {(0.0, 0): (110.0, 100.0), (0.0, 1): (143.17, 100.0), (0.0, 3): (221.78, 100.0),
                  (0.5, 0): (110.0, 90.0), (0.5, 1): (220.0, 0.0), (0.5, 3): (440.0, 0.0)}
        sims = {(0.0, 0): (109.74, 98.92), (0.0, 1): (141.11, 100.22), (0.0, 3): (226.03, 99.96),
                (0.5, 0): (110.40, 87.83), (0.5, 1): (221.47, 0.64), (0.5, 3): (443.99, 0.38)}
        for (w, r), (att, good) in expect.items():
            e = I_raw.retry_equilibrium(110, 100, r, w)
            s = I.retry_sim(110, 100, r, w)
            with self.subTest(w=w, r=r):
                self.assertAlmostEqual(e["attempts"], att, delta=0.0051)
                self.assertAlmostEqual(e["goodput"], good, delta=0.0051)
                self.assertAlmostEqual(s["attempts"], sims[(w, r)][0], delta=0.0051)
                self.assertAlmostEqual(s["goodput"], sims[(w, r)][1], delta=0.0051)
        self.assertAlmostEqual(I_raw.success_fraction(110, 100, 0.5), (100 / 110 - 0.5) / 0.5)
        self.assertAlmostEqual(110 * (100 / 110 - 0.5) / 0.5, 90.0)


if __name__ == "__main__":
    unittest.main()
