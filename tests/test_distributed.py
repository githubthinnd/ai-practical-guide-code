"""Reproduce every number printed in the chapter "Distributed Training" (numpy 2.3.4, torch 2.15.0 in code/.venv)."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import distributed as D_raw
    from aiguide.memo import memo_module
    D = memo_module(D_raw)                      # the checkpoint simulation is cached, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF3 = 0.00051
HALF4 = 0.000051


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestCollectives(unittest.TestCase):
    def test_ring(self):
        for p, n, sent, naive in ((2, 1000, 1000, 2000), (4, 1003, 1504.5, 6018), (8, 1000, 1750, 14000)):
            r = D_raw.allreduce_check(p=p, n=n)
            with self.subTest(p=p):
                self.assertLess(r["max_err"], 1e-12)
                self.assertAlmostEqual(r["sent_per_worker"], sent)
                self.assertAlmostEqual(r["formula"], sent)
                self.assertEqual(r["naive_root"], naive)
                self.assertEqual(r["steps"], 2 * (p - 1))

    def test_hand_example(self):
        xs = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]), np.array([7.0, 8.0, 9.0])]
        res, sent = D_raw.ring_allreduce(xs)
        for r in res:
            self.assertEqual(r.tolist(), [12.0, 15.0, 18.0])
        self.assertEqual(sent, 12)                 # 4 elements per worker
        self.assertEqual(2 * (3 - 1) * 3 / 3, 4)
        # states after the two reduce-scatter steps, as printed in the worked example
        p = 3
        ch = [[x[k:k + 1].copy() for k in range(3)] for x in xs]
        states = []
        for s in range(p - 1):
            msgs = [ch[i][(i - s) % p].copy() for i in range(p)]
            for i in range(p):
                ch[(i + 1) % p][(i - s) % p] += msgs[i]
            states.append([[float(c[0]) for c in w] for w in ch])
        self.assertEqual(states[0], [[1, 2, 12], [5, 5, 6], [7, 13, 9]])
        self.assertEqual(states[1], [[1, 15, 12], [5, 5, 18], [12, 13, 9]])

    def test_dp_step(self):
        a = D_raw.dp_step(1.3e9, 16384, 8)
        self.assertAlmostEqual(a["compute"], 1.065, delta=HALF3)
        self.assertAlmostEqual(a["comm"] * 1e3, 45.6, delta=0.051)
        self.assertAlmostEqual(a["fraction"], 0.041, delta=HALF3)
        b = D_raw.dp_step(1.3e9, 2048, 64)
        self.assertAlmostEqual(b["compute"] * 1e3, 133.1, delta=0.051)
        self.assertAlmostEqual(b["comm"] * 1e3, 51.8, delta=0.051)
        self.assertAlmostEqual(b["fraction"], 0.280, delta=HALF3)
        # printed steps
        self.assertAlmostEqual(6 * 1.3e9 * 16384 / (0.4 * 3e14), 1.065, delta=HALF3)
        self.assertAlmostEqual(2 * 7 / 8 * 2.6e9 / 1e11 * 1e3, 45.5, delta=0.051)
        self.assertAlmostEqual(2 * 7 * 5e-6 * 1e3, 0.07, places=9)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestDataParallel(unittest.TestCase):
    def test_equivalence(self):
        r = D_raw.data_parallel_check()
        self.assertLess(r["dp_err"], 1e-15)
        self.assertLess(r["acc_err"], 1e-15)
        self.assertEqual(r["n_params"], 195)


@unittest.skipUnless(HAVE, "needs numpy")
class TestZero(unittest.TestCase):
    def test_zero1(self):
        r = D_raw.zero1_check()
        self.assertEqual(r["max_err"], 0.0)
        self.assertEqual((r["state_full"], r["state_per_worker"]), (2000, 500))

    def test_memory(self):
        m = D_raw.zero_memory(7.5e9, 64)
        self.assertAlmostEqual(m["baseline"] / 1e9, 120.0)
        self.assertAlmostEqual(m["os"] / 1e9, 31.4, delta=0.051)
        self.assertAlmostEqual(m["os_g"] / 1e9, 16.6, delta=0.051)
        self.assertAlmostEqual(m["os_g_p"] / 1e9, 1.9, delta=0.051)
        self.assertAlmostEqual(m["os_g_p"] / 1e9, 1.875)
        m7 = D_raw.zero_memory(7e9, 8)
        self.assertAlmostEqual(m7["baseline"] / 1e9, 112.0)
        self.assertAlmostEqual(m7["os"] / 1e9, 38.5)
        self.assertAlmostEqual(m7["os_g"] / 1e9, 26.25)
        self.assertAlmostEqual(m7["os_g_p"] / 1e9, 14.0)

    def test_activations(self):
        self.assertAlmostEqual(D_raw.activation_bytes(2048, 1, 4096, 32, 32) / 1e9, 30.6, delta=0.051)
        self.assertAlmostEqual(2048 * 4096 * (34 + 5 * 32 * 2048 / 4096) / 1e6, 956.3, delta=0.051)
        self.assertEqual(5 * 32 * 2048 / 4096, 80)


@unittest.skipUnless(HAVE, "needs numpy")
class TestModelParallel(unittest.TestCase):
    def test_tensor_parallel(self):
        r = D_raw.tensor_parallel_check()
        self.assertTrue(all(v < 1e-13 for v in r.values()))

    def test_pipeline(self):
        expect = {(4, 4): 0.4286, (4, 8): 0.2727, (4, 16): 0.1579, (4, 32): 0.0857, (8, 8): 0.4667, (8, 32): 0.1795}
        for (p, m), frac in expect.items():
            r = D_raw.simulate_gpipe(p, m)
            with self.subTest(p=p, m=m):
                self.assertAlmostEqual(r["idle"], r["formula"], places=12)
                self.assertAlmostEqual(r["formula"], frac, delta=HALF4)
                self.assertAlmostEqual((p - 1) / (m + p - 1), frac, delta=HALF4)
                self.assertEqual(r["makespan"], 2 * (m + p - 1))
                self.assertEqual(r["peak_activations_1f1b"], min(m, p))

    @reference_numbers
    def test_expert_overflow(self):
        expect = {(1024, 8, 1.0): (0.0330, 0.0328), (4096, 64, 1.0): (0.0494, 0.0494),
                  (4096, 64, 1.25): (0.00127, 0.00128)}
        for (T, E, cf), (exact, sim) in expect.items():
            with self.subTest(T=T, E=E, cf=cf):
                self.assertAlmostEqual(D_raw.expert_overflow(T, E, cf), exact,
                                       delta=HALF4 if exact > 0.01 else 0.0000051)
                self.assertAlmostEqual(D_raw.expert_overflow_sim(T, E, cf), sim,
                                       delta=HALF4 if sim > 0.01 else 0.0000051)
        self.assertLess(D_raw.expert_overflow(4096, 64, 1.5), 1e-5)
        self.assertAlmostEqual(D_raw.expert_overflow(1024, 8, 1.25), 4.2e-5, delta=0.051e-5)


@unittest.skipUnless(HAVE, "needs numpy")
class TestCheckpoint(unittest.TestCase):
    def test_young(self):
        self.assertAlmostEqual(D_raw.young_interval(0.1, 10.0), math.sqrt(2), places=12)
        self.assertAlmostEqual(math.sqrt(2), 1.414, delta=HALF3)

    def test_table(self):
        t = D.checkpoint_table()
        expect = {0.25: (0.292, 0.298), 0.5: (0.184, 0.192), 1.0: (0.130, 0.140), 1.4142: (0.124, 0.135),
                  2.0: (0.130, 0.144), 4.0: (0.184, 0.210)}
        for tau, (f, s) in expect.items():
            with self.subTest(tau=tau):
                self.assertAlmostEqual(t[tau]["formula"], f, delta=HALF3)
                self.assertAlmostEqual(t[tau]["sim"], s, delta=HALF3)
        sims = {k: v["sim"] for k, v in t.items()}
        self.assertEqual(min(sims, key=sims.get), 1.4142)
        # printed first-order steps: f = 0.1/1.4142 + 1.4142/20
        f = 0.1 / 1.4142 + 1.4142 / 20
        self.assertAlmostEqual(f, 0.1414, delta=HALF4)
        self.assertAlmostEqual(0.1414 / 1.1414, 0.124, delta=HALF3)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE, "needs numpy")
class TestPrintedArithmetic(unittest.TestCase):
    def test_text_numbers(self):
        self.assertAlmostEqual(2 * 7 / 8 * 2.6, 4.55)                        # GB sent per GPU, 8 GPUs
        self.assertAlmostEqual(14 + 2 * 30.6, 75.2)                          # ZeRO-3 state plus two sequences
        p = 4
        self.assertAlmostEqual((p - 1) / (27 + p - 1), 0.1)                 # exactly 10% at m = 27, so below needs m > 27
        self.assertLess((p - 1) / (28 + p - 1), 0.1)
        t = D.checkpoint_table()
        best = t[1.4142]["sim"]
        self.assertLess(t[1.0]["sim"] - best, 0.01)                          # under one percentage point
        self.assertLess(t[2.0]["sim"] - best, 0.01)
