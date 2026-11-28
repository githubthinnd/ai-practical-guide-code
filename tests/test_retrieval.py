"""Reproduce every number printed in the chapter "Information Retrieval" (torch 2.15.0, CPU, one thread)."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import retrieval as R
    from aiguide.memo import memo_module
    R = memo_module(R)   # expensive experiments cached on disk, see aiguide/memo.py
except ImportError:                                  # pragma: no cover
    R = None

TICKETS = ["tôi thấy mạng chậm vào buổi tối", "tôi thấy hóa đơn tôi cao", "mạng của tôi mất từ tối qua"]
QUERY = "mạng chậm buổi tối".split()


def _needs_libs():
    if R is None:
        raise unittest.SkipTest("numpy/torch not installed; run `make venv`")


class TestIndexAndBM25(unittest.TestCase):
    def setUp(self):
        _needs_libs()
        self.docs = [t.split() for t in TICKETS]
        self.index = R.build_index(self.docs)
        self.lengths = [len(d) for d in self.docs]

    def test_postings(self):
        self.assertEqual(self.index["mạng"], [(0, 1), (2, 1)])
        self.assertEqual(self.index["chậm"], [(0, 1)])
        self.assertEqual(self.index["buổi"], [(0, 1)])
        self.assertEqual(self.index["tối"], [(0, 1), (2, 1)])
        self.assertEqual(sum(len(self.index[t]) for t in QUERY), 6)
        self.assertEqual(self.lengths, [7, 6, 7])

    def test_bm25_by_hand(self):
        self.assertAlmostEqual(math.log(1.6), 0.470004, places=6)
        self.assertAlmostEqual(math.log(1 + 2.5 / 1.5), 0.980829, places=6)
        self.assertAlmostEqual(1.2 * (0.25 + 0.75 * 7 / (20 / 3)), 1.245, places=12)
        self.assertAlmostEqual(0.75 * 7 / (20 / 3), 0.7875, places=12)
        self.assertAlmostEqual(2.2 / 2.245, 0.979955, places=6)
        s = R.bm25_scores(QUERY, self.index, self.lengths)
        self.assertAlmostEqual(s[0], 2.8435, places=4)
        self.assertAlmostEqual(s[2], 0.9212, places=4)
        self.assertNotIn(1, s)
        self.assertAlmostEqual(2 * 0.470004 + 2 * 0.980829, 2.901666, places=6)
        self.assertAlmostEqual(2.901666 * 0.979955, 2.8435, places=4)
        self.assertAlmostEqual(2 * 0.470004 * 0.979955, 0.9212, places=4)

    def test_saturation_and_rsj(self):
        for tf, want in ((1, 1.0), (2, 1.375), (5, 1.774), (10, 1.964)):
            self.assertAlmostEqual(tf * 2.2 / (tf + 1.2), want, places=3)
        self.assertAlmostEqual(math.log(0.5 / 3.5), -1.946, places=3)
        self.assertAlmostEqual(math.log(1 + 0.5 / 3.5), 0.134, places=3)

    def test_exercise_c1(self):
        s0 = R.bm25_scores(QUERY, self.index, self.lengths, b=0.0)
        self.assertAlmostEqual(s0[0], 2.901666, places=5)
        s2 = R.bm25_scores(QUERY, self.index, self.lengths, k1=2.0)
        self.assertGreater(s2[0], s2[2])
        self.assertGreater(s0[0], s0[2])


class TestFusionAndMetrics(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_rrf_by_hand(self):
        A, B = ["A", "B", "C", "D"], ["C", "A", "E", "B"]
        self.assertEqual(R.reciprocal_rank_fusion([A, B]), ["A", "C", "B", "E", "D"])
        for d, want in {"A": 0.032522, "B": 0.031754, "C": 0.032266, "D": 0.015625, "E": 0.015873}.items():
            got = sum(1 / (60 + r.index(d) + 1) for r in (A, B) if d in r)
            self.assertAlmostEqual(got, want, places=6)

    def test_exercise_c2(self):
        A, B = ["A", "B", "C", "D"], ["C", "A", "E", "B"]
        self.assertEqual(R.reciprocal_rank_fusion([A, B], k=1), ["A", "C", "B", "E", "D"])
        self.assertAlmostEqual((1 / 2 + 1 / 3) / (1 / 5), 4.1667, places=4)
        self.assertAlmostEqual((1 / 61 + 1 / 62) / (1 / 64), 2.0814, places=4)
        rec, _, nd = R.recall_rr_ndcg(["A", "C", "B", "E", "D"], {"C", "E"}, k=3)
        self.assertAlmostEqual(rec, 0.5)
        self.assertAlmostEqual(nd, 0.386853, places=6)

    def test_zscore_of_outstanding_document(self):
        N = 2000
        s = np.zeros(N)
        s[0] = 12.0
        z = R.zscore_fusion(s, np.zeros(N), 1.0)
        self.assertAlmostEqual(z[0], math.sqrt(N - 1), places=4)
        self.assertAlmostEqual(math.sqrt(1999), 44.7, places=1)
        self.assertAlmostEqual(0.2 * math.sqrt(1999), 8.94, places=2)

    def test_exercise_c3(self):
        N = 2000
        s = np.zeros(N)
        s[:2] = 5.0
        z = R.zscore_fusion(s, np.zeros(N), 1.0)
        self.assertAlmostEqual(z[0], math.sqrt((N - 2) / 2), places=4)

    def test_metrics_by_hand(self):
        r = [5, 2, 9, 7, 1, 3, 8, 4, 6, 0]
        rec, rr, nd = R.recall_rr_ndcg(r, {2, 7, 4}, k=5)
        self.assertAlmostEqual(rec, 0.6667, places=4)
        self.assertEqual(rr, 0.5)
        self.assertAlmostEqual(nd, 0.4982, places=4)
        self.assertAlmostEqual(1 / math.log2(3), 0.630930, places=6)
        self.assertAlmostEqual(1 / math.log2(5), 0.430677, places=6)
        self.assertAlmostEqual(0.630930 + 0.430677, 1.061607, places=6)
        self.assertAlmostEqual(1 + 0.630930 + 0.5, 2.130930, places=6)
        self.assertAlmostEqual(1.061607 / 2.130930, 0.4982, places=4)
        self.assertEqual(R.recall_rr_ndcg(r, {2, 7, 4}, k=10)[0], 1.0)

    def test_mean_pooling_by_hand(self):
        q = np.array([[1, 0], [0.6, 0.8]]).mean(0)
        d = np.array([[0.8, 0.6], [1, 0], [0, 1]]).mean(0)
        np.testing.assert_allclose(q, [0.8, 0.4])
        np.testing.assert_allclose(d, [0.6, 0.533333], atol=5e-7)
        self.assertAlmostEqual(q @ d, 0.693333, places=6)
        self.assertAlmostEqual(np.linalg.norm(q), 0.894427, places=6)
        self.assertAlmostEqual(np.linalg.norm(d), 0.802773, places=6)
        self.assertAlmostEqual(0.693333 / (0.894427 * 0.802773), 0.9656, places=4)


class TestCollection(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_statistics(self):
        b = R.Benchmark()
        self.assertEqual((len(b.test_docs), len(b.test_q), len(b.train_docs)), (2000, 400, 4000))
        self.assertEqual(sum(b.lex.lengths), 36054)
        self.assertAlmostEqual(np.mean(b.lex.lengths), 18.0, delta=0.05)
        touched = [sum(len(b.lex.index.get(t, [])) for t in set(q["toks"])) for q in b.test_q]
        self.assertAlmostEqual(float(np.mean(touched)), 689.4, places=1)
        self.assertAlmostEqual(float(np.mean([len(b.lex.index[t]) for t in R.FILLER])), 576.1, places=1)
        self.assertAlmostEqual(float(np.mean([len(q["rel"]) for q in b.test_q if q["kind"] == "sem"])), 2.15, places=2)


class TestExperiments(unittest.TestCase):
    main = None

    def setUp(self):
        _needs_libs()

    @classmethod
    def results(cls):
        if cls.main is None:
            cls.main = R.main_comparison()
        return cls.main

    @reference_numbers
    def test_main_table(self):
        m = self.results()["metrics"]
        expected = {  # nDCG@10 semantic, identifier, all; recall@10 all; MRR all
            "bm25": (0.408, 1.000, 0.556, 0.566, 0.655),
            "dense": (0.989, 0.061, 0.757, 0.789, 0.761),
            "rrf": (0.584, 0.348, 0.525, 0.656, 0.593),
            "zfusion": (0.865, 0.743, 0.834, 0.902, 0.857),
            "rerank": (0.934, 0.990, 0.948, 0.997, 0.948),
        }
        for name, want in expected.items():
            got = (m[name]["sem"][2], m[name]["id"][2], m[name]["all"][2], m[name]["all"][0], m[name]["all"][1])
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, delta=5e-4, msg=name)

    @reference_numbers
    def test_paired_tests(self):
        r = self.results()
        pq = {k: R.per_query_ndcg(v, r["queries"]) for k, v in r["runs"].items()}
        t = R.paired_test(pq["zfusion"], pq["dense"])
        self.assertAlmostEqual(t["diff"], 0.077, delta=5e-4)
        self.assertAlmostEqual(t["p"], 0.0003, delta=5e-5)
        self.assertAlmostEqual(t["ci"][0], 0.035, delta=5e-4)
        self.assertAlmostEqual(t["ci"][1], 0.120, delta=5e-4)
        t = R.paired_test(pq["rerank"], pq["zfusion"])
        self.assertAlmostEqual(t["diff"], 0.114, delta=5e-4)
        self.assertEqual(t["p"], 0.0)
        self.assertAlmostEqual(t["ci"][0], 0.084, delta=5e-4)
        self.assertAlmostEqual(t["ci"][1], 0.144, delta=5e-4)
        sub = list(range(0, 400, 20))
        t20 = R.paired_test(pq["zfusion"][sub], pq["dense"][sub])
        self.assertAlmostEqual(t20["diff"], -0.001, delta=5e-4)
        self.assertAlmostEqual(t20["ci"][0], -0.157, delta=5e-4)
        self.assertAlmostEqual(t20["ci"][1], 0.171, delta=5e-4)
        self.assertAlmostEqual(t20["p"], 0.99, delta=0.005)
        width400 = 0.120 - 0.035
        self.assertAlmostEqual((0.171 + 0.157) / width400, 3.9, delta=0.1)

    @reference_numbers
    def test_pooling_bias(self):
        r = self.results()
        p = R.pooling_bias(r["runs"], r["queries"])
        self.assertEqual(p["queries_kept"], 298)
        expected = {"bm25": (0.746, 0.898), "dense": (0.679, 0.633), "rrf": (0.638, 0.768),
                    "zfusion": (0.867, 0.910), "rerank": (0.949, 0.816)}
        for name, want in expected.items():
            for g, w in zip(p[name], want):
                self.assertAlmostEqual(g, w, delta=5e-4, msg=name)
        both = R.pooling_bias(r["runs"], r["queries"], pool_from=("bm25", "dense"))
        self.assertEqual(both["queries_kept"], 400)
        for name in expected:
            self.assertLessEqual(abs(both[name][0] - both[name][1]), 0.001)

    def test_alpha_sweep(self):
        want = {0.1: 0.828, 0.2: 0.834, 0.3: 0.802, 0.5: 0.685, 0.7: 0.629, 0.9: 0.585}
        got = R.fusion_alpha_sweep()
        for a, w in want.items():
            self.assertAlmostEqual(got[a], w, delta=5e-4)
        self.assertEqual(max(got, key=got.get), 0.2)

    def test_dense_size_sweep(self):
        got = R.dense_size_sweep()
        want = {300: {"dense": 0.256, "rrf": 0.351, "zfusion": 0.456},
                1000: {"dense": 0.590, "rrf": 0.469, "zfusion": 0.671}}
        for n, row in want.items():
            for k, w in row.items():
                self.assertAlmostEqual(got[n][k], w, delta=5e-4, msg=f"{n} {k}")

    def test_domain_adaptation(self):
        got = R.domain_adaptation()
        self.assertAlmostEqual(got["bm25"], 0.471, delta=5e-4)
        self.assertAlmostEqual(got["base"][0], 0.236, delta=5e-4)
        self.assertAlmostEqual(got["base"][1], 1.000, delta=5e-4)
        want = {30: ((0.247, 0.989), (0.248, 0.976)), 100: ((0.302, 0.950), (0.327, 0.931)),
                300: ((0.553, 0.933), (0.606, 0.937)), 1000: ((0.697, 0.953), (0.739, 0.951))}
        for n, (inb, hard) in want.items():
            for g, w in zip(got[n]["inbatch"] + got[n]["hard"], inb + hard):
                self.assertAlmostEqual(g, w, delta=5e-4, msg=str(n))


if __name__ == "__main__":
    unittest.main()
