"""Reproduce every number printed in the chapter "Vector Search and Vector Databases"."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import vector_search as V
    from aiguide.memo import memo_module
    V = memo_module(V)   # expensive experiments cached on disk, see aiguide/memo.py
except ImportError:                                  # pragma: no cover
    V = None

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/retrieval-agents/vector-search"


def _needs_numpy():
    if V is None:
        raise unittest.SkipTest("numpy not installed; run `make venv`")


class TestExact(unittest.TestCase):
    def setUp(self):
        _needs_numpy()

    def test_cosine_and_l2_by_hand(self):
        q = np.array([0.6, 0.8])
        X = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertTrue(np.allclose(X @ q, [0.6, 0.8]))
        self.assertTrue(np.allclose(((X - q) ** 2).sum(1), [0.8, 0.4]))
        self.assertTrue(np.allclose(2 - 2 * (X @ q), [0.8, 0.4]))
        self.assertEqual(V.exact_search(X, q[None], k=2)[0].tolist(), [1, 0])

    def test_exact_cost(self):
        self.assertEqual(10_000_000 * 768, 7_680_000_000)
        self.assertEqual(10_000_000 * 768 * 4, 30_720_000_000)

    def test_concentration(self):
        c = V.concentration()
        for d, want in ((2, 295.8), (10, 4.20), (100, 0.550), (1000, 0.143)):
            self.assertAlmostEqual(c[d], want, delta=0.05 if d == 2 else 0.005)
        self.assertAlmostEqual(c["clustered"], 1.70, delta=0.005)


class TestIVFAndPQ(unittest.TestCase):
    def setUp(self):
        _needs_numpy()

    def test_ivf_boundary_by_hand(self):
        C = np.array([[0.0, 0.0], [4.0, 0.0]])
        X = np.array([[1.9, 0.0], [2.2, 0.5]])
        lists = [np.array([0]), np.array([1])]
        q = np.array([2.1, 0.0])
        self.assertTrue(np.allclose(((C - q) ** 2).sum(1), [4.41, 3.61]))
        self.assertTrue(np.allclose(((X - q) ** 2).sum(1), [0.04, 0.26]))
        ids, n = V.ivf_search(q, C, lists, X, 1, 1)
        self.assertEqual((ids.tolist(), n), ([1], 3))
        ids, n = V.ivf_search(q, C, lists, X, 1, 2)
        self.assertEqual((ids.tolist(), n), ([0], 4))

    def test_ivf_sweep(self):
        got = V.ivf_sweep()
        want = {1: (0.717, 236.1), 2: (0.895, 326.7), 4: (0.963, 508.7), 8: (0.983, 897.0), 16: (0.995, 1689.1)}
        for p, (r, d) in want.items():
            self.assertAlmostEqual(got[p][0], r, delta=6e-4)
            self.assertAlmostEqual(got[p][1], d, delta=0.05)

    def test_pq_by_hand(self):
        codebooks = [np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])]
        x = np.array([0.9, 1.2, 0.1, 0.8])
        sub1 = ((codebooks[0] - x[:2]) ** 2).sum(1)
        sub2 = ((codebooks[1] - x[2:]) ** 2).sum(1)
        self.assertTrue(np.allclose(sub1, [2.25, 0.05]))
        self.assertTrue(np.allclose(sub2, [0.05, 1.45]))
        codes = np.array([[int(sub1.argmin()), int(sub2.argmin())]])
        self.assertEqual(codes.tolist(), [[1, 0]])
        q = np.array([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(float(V.pq_adc(q, codebooks, codes)[0]), 1.0)
        self.assertAlmostEqual(float(((x - q) ** 2).sum()), 1.50)

    def test_pq_sweep(self):
        got = V.pq_sweep()
        want = {4: (0.299, 0.913), 8: (0.583, 0.998), 16: (0.859, 1.000)}
        for m, (a, b) in want.items():
            self.assertAlmostEqual(got[m][0], a, delta=6e-4)
            self.assertAlmostEqual(got[m][1], b, delta=6e-4)
        self.assertEqual(32 * 4 // 8, 16)


class TestHNSW(unittest.TestCase):
    result = None

    def setUp(self):
        _needs_numpy()

    @classmethod
    def sweep(cls):
        if cls.result is None:
            cls.result = V.hnsw_sweep()
        return cls.result

    def test_levels(self):
        r = self.sweep()
        self.assertEqual(r["layers"], [10000, 587, 33, 4])
        for l, want in ((1, 625), (2, 39.1), (3, 2.4)):
            self.assertAlmostEqual(10000 / 16 ** l, want, delta=0.05)
        # 587 is within two standard deviations of the binomial expectation 625
        self.assertLess(abs(587 - 625) / math.sqrt(10000 * (1 / 16) * (15 / 16)), 2)
        self.assertEqual(r["links"], 252626)
        self.assertAlmostEqual(r["links"] * 4 / 10000, 101.05, places=2)
        self.assertEqual(r["build_distances"], 7657723)

    def test_ef_sweep(self):
        r = self.sweep()
        want = {10: (0.919, 229.5), 20: (0.968, 294.0), 40: (0.983, 388.3), 80: (0.993, 584.8), 160: (0.998, 1100.1)}
        for ef, (rec, d) in want.items():
            self.assertAlmostEqual(r[ef][0], rec, delta=6e-4)
            self.assertAlmostEqual(r[ef][1], d, delta=0.05)

    def test_figure(self):
        ivf = V.ivf_sweep()
        h = self.sweep()
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            for name, data, keys in (("ivf", ivf, (1, 2, 4, 8, 16)), ("hnsw", h, (10, 20, 40, 80, 160))):
                block = re.search(r"%% ann:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name} curve not found")
                pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual(len(pts), len(keys))
                for (x, y), k in zip(pts, keys):
                    self.assertAlmostEqual(x, round(data[k][1], 1), delta=1e-9)
                    self.assertAlmostEqual(y, round(data[k][0], 4), delta=1e-9)


class TestOperations(unittest.TestCase):
    def setUp(self):
        _needs_numpy()

    def test_filtering(self):
        got = V.filtering()
        want = {0.5: (4953, 0.995, 10.0), 0.1: (1012, 0.868, 8.86), 0.01: (98, 0.103, 1.025)}
        for s, (n, rec, ret) in want.items():
            self.assertEqual(got[s]["allowed"], n)
            self.assertEqual(got[s]["pre_distances"], n)
            self.assertAlmostEqual(got[s]["post_recall"], rec, delta=6e-4)
            self.assertAlmostEqual(got[s]["returned"], ret, delta=1e-3)

    def test_drift(self):
        got = V.drift()
        self.assertEqual(got["new_queries"], 42)
        self.assertEqual(got["max_list"], (289, 222))
        want = {("stale", 4): (0.937, 0.514, 523.1), ("retrained", 4): (0.963, 0.964, 508.7),
                ("stale", 8): (0.977, 0.681, 926.7), ("retrained", 8): (0.982, 0.988, 897.0)}
        for key, (old, new, d) in want.items():
            self.assertAlmostEqual(got[key][0], old, delta=6e-4)
            self.assertAlmostEqual(got[key][1], new, delta=6e-4)
            self.assertAlmostEqual(got[key][2], d, delta=0.05)


class TestCapacity(unittest.TestCase):
    def setUp(self):
        _needs_numpy()

    def test_index_bytes(self):
        b = V.index_bytes(10_000_000, 768, M=32, pq_m=96)
        self.assertEqual(b["raw"], 30_720_000_000)
        self.assertAlmostEqual(b["hnsw_links"] / 1e9, 2.60, places=2)
        self.assertEqual(10_000_000 * 64 * 4, 2_560_000_000)
        self.assertAlmostEqual(1 / 62, 0.0161, places=4)
        self.assertEqual(b["pq_codes"], 960_000_000)
        self.assertEqual(b["pq_codebooks"], 786_432)
        self.assertEqual(768 // 96, 8)
        self.assertAlmostEqual(30.72 / 0.96, 32.0)
        self.assertAlmostEqual(3 * (30.72 + 2.60), 99.96, places=2)
        self.assertAlmostEqual(30.72 / 2, 15.36)


if __name__ == "__main__":
    unittest.main()
