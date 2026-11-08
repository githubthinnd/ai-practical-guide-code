"""Reproduce every number printed in the chapter "GPU Computing" (numpy 2.3.4, torch 2.15.0 in code/.venv). Wall-clock
measurements are in test_gpu_timing.py."""
import math
import unittest

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import gpu as G
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF3 = 0.00051
HALF4 = 0.000051


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestThreadsAndWarps(unittest.TestCase):
    def test_vector_add(self):
        r = G.vector_add(1000, block=256)
        self.assertEqual((r["grid"], r["threads"], r["idle"]), (4, 1024, 24))
        self.assertEqual(r["max_err"], 0.0)

    def test_coalescing(self):
        t = G.coalescing_table()
        expect = {1: (4, 1.0), 2: (8, 0.5), 4: (16, 0.25), 8: (32, 0.125), 16: (32, 0.125), 32: (32, 0.125)}
        for s, (sec, eff) in expect.items():
            self.assertEqual(t[s]["sectors"], sec)
            self.assertAlmostEqual(t[s]["efficiency"], eff)
            self.assertEqual(t[s]["bytes"], 32 * sec)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestRoofline(unittest.TestCase):
    def test_tiled_matmul(self):
        t = G.matmul_traffic()
        expect = {1: (524288, 3, 0.248), 4: (131072, 48, 0.970), 8: (65536, 192, 1.882), 16: (32768, 768, 3.556),
                  32: (16384, 3072, 6.4)}
        for T, (loads, fast, inten) in expect.items():
            with self.subTest(T=T):
                self.assertEqual(t[T]["loads"], loads)
                self.assertEqual(t[T]["loads"], t[T]["formula"])
                self.assertEqual(t[T]["fast_words"], fast)
                self.assertAlmostEqual(t[T]["intensity"], inten, delta=HALF3)
                self.assertLess(t[T]["err"], 1e-12)
        # intensity in FP32 words: 2 n^3 FLOPs over 4 (2 n^3 / T + n^2) bytes
        self.assertAlmostEqual(2 * 64 ** 3 / (4 * (2 * 64 ** 3 / 32 + 64 ** 2)), 6.4)

    def test_linear_layer(self):
        expect = {1: (0.9995, 16.79, "memory"), 64: (62.06, 17.30, "memory"), 162: (150.12, 18.12, "compute"),
                  256: (227.56, 28.63, "compute")}
        for b, (inten, us, bound) in expect.items():
            r = G.linear_layer_intensity(b, 4096, 4096)
            with self.subTest(batch=b):
                self.assertAlmostEqual(r["intensity"], inten, delta=0.0051 if b > 1 else HALF4)
                self.assertAlmostEqual(r["time"] * 1e6, us, delta=0.0051)
                self.assertEqual(r["bound"], bound)
        self.assertAlmostEqual(4096 / 4098, 0.9995, delta=HALF4)
        self.assertAlmostEqual(64 * 4096 / (4096 + 128), 62.06, delta=0.0051)
        self.assertAlmostEqual(256 * 4096 / (4096 + 512), 227.56, delta=0.0051)
        self.assertAlmostEqual(150 * 4096 / (4096 - 300), 161.85, delta=0.0051)
        self.assertAlmostEqual(33570816 / 2e12 * 1e6, 16.79, delta=0.0051)
        self.assertAlmostEqual(2 * 256 * 4096 * 4096 / 3e14 * 1e6, 28.63, delta=0.0051)
        # tokens per second
        self.assertAlmostEqual(1 / G.linear_layer_intensity(1, 4096, 4096)["time"] / 1e3, 59.6, delta=0.051)
        t256 = G.linear_layer_intensity(256, 4096, 4096)["time"]
        self.assertAlmostEqual(256 / t256 / 1e6, 8.94, delta=0.0051)
        self.assertAlmostEqual((256 / t256) / (1 / G.linear_layer_intensity(1, 4096, 4096)["time"]), 150, delta=0.51)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestFormats(unittest.TestCase):
    def test_table(self):
        t = G.formats_table()
        for name, info in t.items():
            if "torch" in info:
                with self.subTest(name):
                    self.assertEqual(info["eps"], info["torch"]["eps"])
                    self.assertEqual(info["max"], info["torch"]["max"])
                    self.assertEqual(info["min_normal"], info["torch"]["min_normal"])
        self.assertEqual(t["FP16"]["max"], 65504.0)
        self.assertEqual(t["FP8 E4M3"]["max"], 448.0)
        self.assertEqual(t["FP8 E5M2"]["max"], 57344.0)
        self.assertEqual(t["TF32"]["eps"], 2 ** -10)
        self.assertEqual(t["TF32"]["min_normal"], t["FP32"]["min_normal"])
        self.assertEqual(t["TF32"]["bits"], 19)
        self.assertAlmostEqual(t["FP8 E4M3"]["min_subnormal"], 0.001953125)
        self.assertAlmostEqual(t["FP8 E5M2"]["min_subnormal"], 1.52587890625e-05)
        # printed derivations
        self.assertEqual((2 - 2 ** -10) * 2 ** 15, 65504)
        self.assertEqual((2 - 2 * 2 ** -3) * 2 ** 8, 448)
        self.assertAlmostEqual(2 ** -14, 6.10e-5, delta=0.0051e-5)
        self.assertAlmostEqual(2 ** -10, 0.000977, delta=0.0000006)

    def test_accumulation(self):
        a = G.accumulation_error()
        expect = {256: (63.41, 0.0104, 2.6e-9), 1024: (253.07, 0.174, 4.6e-7), 4096: (1019.37, 0.749, 1.4e-7),
                  16384: (4126.60, 0.938, 1.5e-6)}
        for n, (exact, bf, fp) in expect.items():
            with self.subTest(n=n):
                self.assertAlmostEqual(a[n]["exact"], exact, delta=0.0051)
                self.assertAlmostEqual(a[n]["bf16"], bf, delta=HALF4 if n == 256 else HALF3)
                self.assertAlmostEqual(a[n]["fp32"] / fp, 1, delta=0.05 / fp * fp / 1.4)
        for n in (4096, 16384):     # the BF16 running sum stalls at 256
            self.assertAlmostEqual(a[n]["exact"] * (1 - a[n]["bf16"]), 256.0, places=9)
        self.assertEqual(2 ** -7 * 256, 2.0)

    def test_fp8_scaling(self):
        r = G.fp8_scaling()
        self.assertEqual(r[("E4M3", False)]["zero"], 1.0)
        self.assertAlmostEqual(r[("E5M2", False)]["zero"], 0.0617, delta=HALF4)
        self.assertAlmostEqual(r[("E5M2", False)]["median_rel"], 0.0596, delta=HALF4)
        for name, med in (("E4M3", 0.0218), ("E5M2", 0.0431)):
            self.assertEqual(r[(name, True)]["zero"], 0.0)
            self.assertAlmostEqual(r[(name, True)]["median_rel"], med, delta=HALF4)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestAttention(unittest.TestCase):
    def test_exact(self):
        r = G.attention_check()
        self.assertTrue(all(v < 1e-13 for v in r.values()))

    def test_online_softmax_example(self):
        x, v = np.array([1.0, 3.0, 2.0, 5.0]), np.array([10.0, 20.0, 30.0, 40.0])
        e2, e3 = math.exp(-2), math.exp(-3)
        self.assertAlmostEqual(e2, 0.135335, places=6)
        self.assertAlmostEqual(e3, 0.049787, places=6)
        s1, o1 = e2 + 1, e2 * 10 + 20
        self.assertAlmostEqual(s1, 1.135335, places=6)
        self.assertAlmostEqual(o1, 21.353353, places=6)
        s2, o2 = s1 * e2 + e3 + 1, o1 * e2 + e3 * 30 + 40
        self.assertAlmostEqual(s2, 1.203438, places=6)
        self.assertAlmostEqual(o2, 44.383474, places=6)
        self.assertAlmostEqual(o2 / s2, 36.8806, delta=HALF4)
        # printed steps with the rounded numbers
        self.assertAlmostEqual(1.135335 * 0.135335, 0.153651, delta=0.0000006)
        self.assertAlmostEqual(0.153651 + 0.049787 + 1, 1.203438, places=6)
        self.assertAlmostEqual(21.353353 * 0.135335, 2.889856, delta=0.0000011)
        self.assertAlmostEqual(2.889856 + 0.049787 * 30 + 40, 44.383466, delta=0.0000011)
        self.assertAlmostEqual(44.383466 / 1.203438, 36.8806, delta=HALF4)
        w = np.exp(x - x.max())
        self.assertAlmostEqual(w.sum(), s2, places=12)
        self.assertAlmostEqual((w @ v) / w.sum(), o2 / s2, places=12)
        # the chapter's function gives the same with one query row
        out = G.flash_attention(np.array([[1.0]]), np.array([[1.0], [3.0], [2.0], [5.0]]), v[:, None], 2)
        self.assertAlmostEqual(out[0, 0], o2 / s2, places=12)

    def test_traffic(self):
        expect = {64: (68157440, 34078720, 2.0), 128: (68157440, 17301504, 3.94), 256: (68157440, 8912896, 7.65)}
        for bq, (std, tiled, ratio) in expect.items():
            r = G.attention_traffic(4096, 64, bq)
            self.assertEqual((r["standard"], r["tiled"]), (std, tiled))
            self.assertAlmostEqual(r["ratio"], ratio, delta=0.0051)
        self.assertAlmostEqual(2 * 128 / 64, 4)


@unittest.skipUnless(HAVE, "needs numpy")
class TestAmdahl(unittest.TestCase):
    def test_amdahl(self):
        self.assertAlmostEqual(G.amdahl(0.2, 2), 1.111, delta=HALF3)
        self.assertAlmostEqual(G.amdahl(0.2, 1e15), 1.25, delta=1e-9)
        self.assertAlmostEqual(1 / (0.8 + 0.1), 1.111, delta=HALF3)


if __name__ == "__main__":
    unittest.main()
