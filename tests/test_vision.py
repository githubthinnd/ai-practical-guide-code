"""Reproduce every number printed in the chapter "Computer Vision in Manufacturing and Operations" (numpy and torch on one
CPU thread, in code/.venv). Defects of the P03 surfaces are planted, so recall, false alarms and the effect of lighting,
blur and unseen defect types are measured against known truth. Wall-clock claims are in test_vision_timing.py."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import vision as V_raw
    from aiguide.memo import memo_module
    V = memo_module(V_raw, skip=("cpu_latency",))     # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H1, H2, H3, H4 = 0.051, 0.0051, 0.00051, 0.000051


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestOperatingPoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = V.operating_points()

    def test_worked_example(self):
        # prevalence 0.5%, recall 0.781, false-alarm rate 0.92%
        self.assertAlmostEqual(0.005 * 0.781, 0.003905)
        self.assertAlmostEqual(0.995 * 0.0092, 0.009154)
        self.assertAlmostEqual(0.003905 / (0.003905 + 0.009154), 0.299, delta=H3)
        self.assertAlmostEqual(V_raw.ppv(0.005, 0.781, 0.0092), 0.299, delta=H3)
        self.assertAlmostEqual(V_raw.ppv(0.5, 0.781, 0.0092), 0.988, delta=H3)
        self.assertAlmostEqual(1e6 * 0.005 * (1 - 0.781), 1095.0)
        self.assertAlmostEqual(1e6 * 0.009154, 9154.0)
        self.assertAlmostEqual(1000 * (0.005 * 0.219 * 50 + 0.009154 * 1), 63.9, delta=H1)

    @reference_numbers
    def test_table(self):
        r = self.r
        self.assertAlmostEqual(r["auc"], 0.979, delta=H3)
        self.assertEqual(r["no_inspection_cost"], 250.0)
        expect = {0.01: (78.1, 0.92, 29.9, 1096, 9156, 63.95), 0.02: (83.5, 1.94, 17.8, 827, 19330, 60.67),
                  0.05: (91.0, 4.91, 8.5, 450, 48834, 71.34), 0.10: (94.1, 9.92, 4.6, 294, 98686, 113.36)}
        for f, (rec, fpr, ppv, esc, fr, cost) in expect.items():
            e = r[f]
            with self.subTest(f=f):
                self.assertAlmostEqual(100 * e["recall"], rec, delta=H1)
                self.assertAlmostEqual(100 * e["fpr"], fpr, delta=H2)
                self.assertAlmostEqual(100 * e["ppv"], ppv, delta=H1)
                self.assertAlmostEqual(e["escapes_ppm"], esc, delta=0.51)
                self.assertAlmostEqual(e["false_rejects_ppm"], fr, delta=0.51)
                self.assertAlmostEqual(e["cost_per_1000"], cost, delta=H2)
        self.assertAlmostEqual(100 * r[0.01]["ppv_balanced"], 98.8, delta=H1)
        b = r["best"]
        self.assertAlmostEqual(b["target"], 0.023)
        self.assertAlmostEqual(100 * b["recall"], 87.8, delta=H1)
        self.assertAlmostEqual(100 * b["fpr"], 2.25, delta=H2)
        self.assertAlmostEqual(b["cost_per_1000"], 52.96, delta=H2)
        self.assertAlmostEqual(100 * (1 - 52.96 / 250), 78.8, delta=H1)
        self.assertAlmostEqual(b["escapes_ppm"], 612, delta=0.51)
        self.assertAlmostEqual(b["false_rejects_ppm"], 22382, delta=0.51)
        self.assertAlmostEqual(100 * b["ppv"], 16.4, delta=H1)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestAnomaly(unittest.TestCase):
    @reference_numbers
    def test_experiment(self):
        r = V.anomaly_experiment()
        expect = {"range": (0.676, 0.766, 0.693), "patch3": (0.973, 1.000, 0.535), "patch5": (0.983, 1.000, 0.539),
                  "supervised5": (0.467, 0.406, 0.435), "supervised20": (0.596, 0.685, 0.541),
                  "supervised100": (0.928, 0.997, 0.507)}
        for k, (known, ring, stain) in expect.items():
            with self.subTest(k=k):
                self.assertAlmostEqual(r[k]["known"], known, delta=H3)
                self.assertAlmostEqual(r[k]["ring"], ring, delta=H3)
                self.assertAlmostEqual(r[k]["stain"], stain, delta=H3)

    def test_patch_model(self):
        rng = np.random.default_rng(0)
        good = rng.normal(0.5, 0.04, (20, 16, 16))
        mu, prec = V_raw.fit_patch_gaussian(good)
        self.assertEqual(mu.shape, (9,))
        clean = rng.normal(0.5, 0.04, (16, 16))
        scratched = clean.copy()
        scratched[8, 3:12] += 0.3
        self.assertGreater(V_raw.anomaly_score(scratched, mu, prec), 5 * V_raw.anomaly_score(clean, mu, prec))
        self.assertEqual(V_raw.patches(clean).shape, (14 * 14, 9))


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestEdge(unittest.TestCase):
    @reference_numbers
    def test_export_and_quantization(self):
        r = V.edge_experiment()
        self.assertEqual(r["params"], 5954)
        self.assertEqual((r["bytes_fp32"], r["bytes_int8"]), (23816, 5954))
        self.assertEqual(r["params"] // 2 + r["params"] % 2, 2977)          # 4-bit weights, two per byte
        self.assertEqual(r["export_max_diff"], 0.0)
        self.assertTrue(r["export_ok"])
        self.assertAlmostEqual(r["fp32"]["auc"], 0.9794, delta=H4)
        self.assertAlmostEqual(r["int8"]["auc"], 0.9794, delta=H4)
        self.assertAlmostEqual(r["int4"]["auc"], 0.9787, delta=H4)
        self.assertAlmostEqual(100 * r["fp32"]["recall_1pct"], 78.1, delta=H1)
        self.assertAlmostEqual(100 * r["int8"]["recall_1pct"], 78.1, delta=H1)
        self.assertAlmostEqual(100 * r["int4"]["recall_1pct"], 78.3, delta=H1)

    def test_tiling(self):
        t = V_raw.tiling_example()
        self.assertEqual(math.ceil((3000 - 256) / 224) + 1, 14)
        self.assertEqual(math.ceil((4096 - 256) / 224) + 1, 19)
        self.assertEqual(t["tiles"], 266)
        self.assertEqual((t["inference_ms"], t["total_ms"], t["budget_ms"]), (1064.0, 1214.0, 1000.0))
        self.assertAlmostEqual(t["max_ms_per_tile"], 3.2, delta=H1)
        self.assertAlmostEqual(t["megapixels"], 12.3, delta=H1)
        self.assertAlmostEqual(t["raw_mbit_s"], 98.3, delta=H1)

    def test_optics(self):
        self.assertAlmostEqual(V_raw.blur_pixels(500, 0.001, 0.1), 5.0)
        self.assertAlmostEqual(0.1 / 500 * 1000, 0.2)                 # exposure (ms) for one pixel of blur
        self.assertAlmostEqual(0.3 / 3, 0.1)                           # mm per pixel for a 0.3 mm defect on 3 pixels
        self.assertAlmostEqual(400 / 0.1, 4000)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestPhysical(unittest.TestCase):
    @reference_numbers
    def test_lighting(self):
        r = V.lighting_experiment()
        expect = {"fixed": (0.524, 0.911, 0.979, 0.973, 0.958), "per_image": (0.970, 0.970, 0.970, 0.970, 0.964),
                  "augmented": (0.964, 0.984, 0.986, 0.983, 0.974)}
        for k, vals in expect.items():
            for g, v in zip((0.6, 0.8, 1.0, 1.2, 1.4), vals):
                with self.subTest(k=k, g=g):
                    self.assertAlmostEqual(r[k][g], v, delta=H3)
        self.assertAlmostEqual(r["fixed"][1.0] - r["per_image"][1.0], 0.009, delta=H3)

    @reference_numbers
    def test_blur(self):
        r = V.blur_experiment()
        expect = {1: (0.979, 0.988, 0.971), 2: (0.757, 0.729, 0.787), 4: (0.551, 0.534, 0.567), 8: (0.494, 0.497, 0.490)}
        for L, (a, sc, sp) in expect.items():
            with self.subTest(L=L):
                self.assertAlmostEqual(r[L]["all"], a, delta=H3)
                self.assertAlmostEqual(r[L]["scratch"], sc, delta=H3)
                self.assertAlmostEqual(r[L]["spot"], sp, delta=H3)


if __name__ == "__main__":
    unittest.main()
