"""Reproduce every number printed in the chapter "Computer Science Foundations for AI Engineers".

Machine-independent quantities (FLOPs, comparisons, probes, bytes, charges, rows) are asserted exactly. Wall-clock
experiments are machine dependent: the chapter prints the author's measurements and these tests assert only the
ratios the text relies on, with wide margins. About 40 seconds."""
import math
import unittest

from aiguide import cs_foundations as C
from aiguide.refplatform import reference_numbers

# Measures wall-clock time: tools/run_tests.py runs this module alone, never next to other tests.
EXCLUSIVE = True

try:
    import numpy  # noqa: F401
except ImportError:                                   # pragma: no cover
    numpy = None


class TestComplexity(unittest.TestCase):
    def test_chain_flops(self):
        dims = [10, 100, 5, 50]
        self.assertEqual(C.chain_flops(dims, ((0, 1), 2)), 15000)
        self.assertEqual(C.chain_flops(dims, (0, (1, 2))), 150000)
        self.assertEqual(2 * 10 * 100 * 5, 10000)
        self.assertEqual(2 * 10 * 5 * 50, 5000)
        self.assertEqual(2 * 100 * 5 * 50, 50000)
        self.assertEqual(2 * 10 * 100 * 50, 100000)
        n = 2000
        self.assertEqual(C.chain_flops([n, n, n, 1], ((0, 1), 2)), 2 * n ** 3 + 2 * n ** 2)
        self.assertEqual(C.chain_flops([n, n, n, 1], (0, (1, 2))), 4 * n ** 2)
        self.assertAlmostEqual((2 * n ** 3 + 2 * n ** 2) / (4 * n ** 2), 1000.5)

    def test_growth_by_hand(self):
        nlogn = 1e6 * math.log2(1e6)
        self.assertAlmostEqual(math.log2(1e6), 19.93, places=2)
        self.assertAlmostEqual(nlogn / 1e7, 1.993, places=3)
        self.assertAlmostEqual(nlogn / 1e9, 0.02, places=3)
        self.assertAlmostEqual(1e12 / nlogn, 50000, delta=500)
        self.assertAlmostEqual(1e6 * 0.010 / 3600, 2.78, places=2)      # one API call per row
        self.assertAlmostEqual(1e6 / 1000 * 0.010, 10.0)                  # batches of 1000
        self.assertEqual(768 * 8, 6144)

    def test_dedup_counts(self):
        d = C.dedup_counts()
        self.assertEqual(d, {"list_eq": 1999000, "set_hashes": 4000, "set_eq": 0})
        self.assertEqual(2000 * 1999 // 2, 1999000)

    def test_dedup_timing_is_quadratic_vs_linear(self):
        t = C.dedup_timing()
        list_growth = t[8000][0] / t[1000][0]          # x 64 if quadratic
        set_growth = t[8000][1] / t[1000][1]           # x 8 if linear
        self.assertGreater(list_growth, 30)
        self.assertLess(set_growth, 20)
        self.assertGreater(t[8000][0] / t[8000][1], 100)

    def test_matvec(self):
        if numpy is None:
            self.skipTest("numpy not installed")
        r = C.matvec_timing()
        self.assertEqual(r["flops_left"], 16_008_000_000)
        self.assertEqual(r["flops_right"], 16_000_000)
        self.assertLess(r["max_diff"], 1e-9)
        self.assertGreater(r["t_left"] / r["t_right"], 5)


class TestDataStructures(unittest.TestCase):
    def test_hash_probes(self):
        want = {0.5: (1.24715, 0.5023), 1: (1.49755, 1.0012), 2: (1.98715, 1.99725), 4: (2.98265, 3.9769)}
        got = C.hash_probes()
        for a, (hit, miss) in want.items():
            self.assertAlmostEqual(got[a]["hit"], hit, places=5)
            self.assertAlmostEqual(got[a]["miss"], miss, places=4)
            self.assertAlmostEqual(got[a]["hit_formula"], 1 + 19999 / (2 * int(20000 / a)), places=9)
            self.assertLess(abs(got[a]["hit"] - got[a]["hit_formula"]), 0.02)
        self.assertAlmostEqual(1 + 19999 / 80000, 1.2500, places=4)
        self.assertAlmostEqual(1 + 19999 / 10000, 2.9999, places=4)

    def test_topk(self):
        r = C.topk_comparisons()
        self.assertEqual((r["heap"], r["sort"]), (100408, 1531959))
        self.assertAlmostEqual(r["n_log2_n"], 1660964, places=0)
        self.assertAlmostEqual(1531959 / 100408, 15.26, places=2)

    def test_kdtree(self):
        want = {2: 0.001004, 4: 0.0030975, 8: 0.052759, 16: 0.974691, 32: 1.0}
        got = C.kdtree_experiment()
        for d, share in want.items():
            self.assertAlmostEqual(got[d], share, places=6)
        self.assertAlmostEqual(0.001004 * 20000, 20.08, places=2)


class TestMemory(unittest.TestCase):
    def setUp(self):
        if numpy is None:
            self.skipTest("numpy not installed")

    def test_access_pattern(self):
        r = C.access_pattern()
        small, large = r[2 ** 12], r[2 ** 24]
        self.assertGreater(large[1] / large[0], 3)     # random access much slower once the array leaves the caches
        self.assertLess(small[1] / small[0], 2)        # but not when it fits in cache

    def test_intensity(self):
        r = C.intensity_experiment()
        self.assertAlmostEqual(r["axpy_intensity"], 1 / 12)
        self.assertAlmostEqual(r["matmul_intensity"], 1024 / 12)
        self.assertAlmostEqual(1024 / 12, 85.33, places=2)
        self.assertGreater(r["matmul_gflops"] / r["axpy_gflops"], 10)


class TestConcurrency(unittest.TestCase):
    def test_amdahl(self):
        self.assertAlmostEqual(C.amdahl(0.9, 8), 4.7059, places=4)
        self.assertAlmostEqual(1 / (0.1 + 0.9 / 8), 4.7059, places=4)
        self.assertAlmostEqual(0.9 / 8, 0.1125)
        self.assertAlmostEqual(C.amdahl(0.9, 1e12), 10, places=6)
        self.assertAlmostEqual(C.amdahl(0.99, 8), 7.4766, places=4)

    @reference_numbers
    def test_gil(self):
        r = C.gil_experiment()
        self.assertLess(r["serial"] / r["threads"], 1.3)     # threads do not help pure-Python CPU work
        self.assertGreater(r["serial"] / r["processes"], 2)  # separate interpreters do

    def test_asyncio(self):
        r = C.asyncio_experiment()
        self.assertGreater(r["sequential"], 0.95)
        self.assertLess(r["concurrent"], 0.2)

    def test_mapreduce(self):
        r = C.mapreduce_experiment()
        self.assertTrue(r["same"])
        self.assertEqual((r["pairs"], r["pairs_combined"], r["distinct"]), (400000, 256234, 5000))
        self.assertEqual(r["top_word"], ("w0", 44128))
        self.assertEqual(r["reducer_pairs"], [39444, 40165, 42933, 44440, 49214, 52484, 54488, 76832])
        self.assertEqual(sum(r["reducer_pairs"]), 400000)
        self.assertAlmostEqual(256234 / 400000, 0.6406, places=4)
        self.assertAlmostEqual(76832 / (400000 / 8), 1.5366, places=4)
        self.assertEqual(2000 * 200, 400000)
        self.assertAlmostEqual(1 / sum(1 / r for r in range(1, 5001)), 0.1100, places=4)
        self.assertAlmostEqual(44128 / 400000, 0.1103, places=4)


class TestDistributed(unittest.TestCase):
    @reference_numbers
    def test_serialization(self):
        r = C.serialization_experiment()
        self.assertEqual((r["json_bytes"], r["csv6_bytes"], r["binary_bytes"]), (2062997, 916024, 800000))
        self.assertTrue(r["json_exact"] and r["binary_exact"])
        self.assertLess(r["csv6_max_rel_err"], 5e-6)
        self.assertAlmostEqual(r["csv6_max_rel_err"], 4.98e-6, delta=1e-8)
        self.assertAlmostEqual(2062997 / 800000, 2.5787, places=4)

    def test_retries(self):
        r = C.retry_experiment()
        self.assertEqual(r[False], {"charges": 11100, "unanswered": 0})
        self.assertEqual(r[True], {"charges": 10000, "unanswered": 0})
        self.assertAlmostEqual(r["expected_charges_no_key"], 11110.4, places=1)
        self.assertAlmostEqual(0.95 * 0.9, 0.855)
        self.assertAlmostEqual(0.95 / 0.855, 1.1111, places=4)

    def test_amdahl_and_retry_by_hand(self):
        s = 0.95 * 0.9
        self.assertAlmostEqual(sum((1 - s) ** t for t in range(5)), 1.1695, places=4)


class TestSQL(unittest.TestCase):
    def test_index_and_point_in_time(self):
        db = C.make_db()
        r = C.index_experiment(db)
        self.assertEqual(r["plan_before"], "SCAN events")
        self.assertEqual(r["plan_after"], "SEARCH events USING INDEX idx_events_customer (customer=?)")
        self.assertTrue(r["same"])
        self.assertEqual(r["rows"], 109)
        self.assertGreater(r["t_before"] / r["t_after"], 20)
        p = C.point_in_time_experiment(db)
        self.assertEqual((p["rows"], p["rows_with_future"]), (2000, 2000))
        self.assertAlmostEqual(p["future_share_of_spend"], 0.3165, places=4)


if __name__ == "__main__":
    unittest.main()
