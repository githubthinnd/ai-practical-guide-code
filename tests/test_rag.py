"""Reproduce every number printed in the chapter "Designing Retrieval-Augmented Generation Systems" (pure Python over
the synthetic knowledge base; BM25 from aiguide.retrieval, which imports torch). About 30 seconds."""
import unittest

try:
    from aiguide import rag as R
except ImportError:                                   # pragma: no cover
    R = None


def _needs_libs():
    if R is None:
        raise unittest.SkipTest("numpy/torch not installed; run `make venv`")


class TestListings(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_chunk_and_read_by_hand(self):
        toks = "p017 f001 f002 p017 warranty is 24 f003 f004 f005".split()
        no = R.chunk(toks, 4)
        self.assertEqual([s for s, _ in no], [0, 4, 8])
        self.assertEqual(no[1][1], ["warranty", "is", "24", "f003"])
        self.assertEqual(R.read([(i, t) for i, (_, t) in enumerate(no)], "p017", "warranty", R.SYN), (None, None))
        ov = R.chunk(toks, 4, 3)
        self.assertEqual(len(ov), 7)
        self.assertEqual(R.read([(i, t) for i, (_, t) in enumerate(ov)], "p017", "warranty", R.SYN), ("24", 3))
        self.assertEqual(R.read([], "p017", "warranty", R.SYN, fallback="12"), ("12", None))

    def test_expand_and_citations(self):
        self.assertEqual(R.expand_query(["p017", "coverage"], R.SYN), ["p017", "warranty", "guarantee", "coverage"])
        self.assertEqual(R.citation_scores(["c1", "c4"], ["c1", "c2", "c3"]), (0.5, 1 / 3))
        self.assertEqual(R.citation_scores([], ["c1"]), (1.0, 0.0))

    def test_split_probability(self):
        for c, want in ((16, 0.8125), (32, 0.9062), (64, 0.9531), (128, 0.9766), (256, 0.9883)):
            self.assertAlmostEqual(1 - (R.FACT_LEN - 1) / c, want, places=4)
        self.assertAlmostEqual(13 / 16, 0.8125)
        self.assertAlmostEqual(16 / 13, 1.2308, places=4)


class TestFigure(unittest.TestCase):
    def test_chunking_figure(self):
        import re
        from pathlib import Path
        chapter = Path(__file__).resolve().parents[2] / "book/parts/retrieval-agents/rag"
        want = {"intact": [0.8155, 0.9183, 0.9638, 0.9835, 0.9895], "raw": [0.7383, 0.7783, 0.735, 0.6983, 0.6267],
                "rewrite": [0.8333, 0.91, 0.9483, 0.9717, 0.9867]}
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for name, values in want.items():
                block = re.search(r"%% chunk:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name} not found")
                pts = [tuple(map(float, q.split(","))) for q in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([int(x) for x, _ in pts], [16, 32, 64, 128, 256])
                self.assertEqual([y for _, y in pts], values)


class TestPipeline(unittest.TestCase):
    kb = qs = None

    def setUp(self):
        _needs_libs()
        if TestPipeline.kb is None:
            TestPipeline.kb = R.KnowledgeBase()
            TestPipeline.qs = R.questions(TestPipeline.kb)

    def test_knowledge_base(self):
        kb = self.kb
        self.assertEqual(len(kb.docs), 1146)
        self.assertEqual(sum(len(d["toks"]) for d in kb.docs), 382914)
        self.assertEqual(len(kb.updated), 106)
        self.assertEqual((len(kb.store(16)), len(kb.store(16, 3))), (24470, 29725))
        self.assertAlmostEqual(29725 / 24470, 1.2148, places=4)

    def test_retriever_matches_listing(self):
        store = self.kb.store(128)
        cached = R.Retriever(store)
        for q in self.qs[:20]:
            query = R.expand_query(q["query"], R.SYN)
            for allowed, latest in ((None, False), ({"public"}, True)):
                self.assertEqual([c["id"] for c in R.retrieve(query, store, 2, allowed, latest)],
                                 [c["id"] for c in cached(query, 2, allowed, latest)])

    def test_chunking_table(self):
        want = {16: (0.8155, 0.7383, 0.8333), 32: (0.9183, 0.7783, 0.91), 64: (0.9638, 0.735, 0.9483),
                128: (0.9835, 0.6983, 0.9717), 256: (0.9895, 0.6267, 0.9867)}
        for size, (intact, raw, rew) in want.items():
            self.assertAlmostEqual(R.intact_rate(self.kb, size), intact, places=4)
            self.assertAlmostEqual(R.run(self.kb, self.qs, size, rewrite=False)["accuracy"], raw, places=4)
            self.assertAlmostEqual(R.run(self.kb, self.qs, size, rewrite=True)["accuracy"], rew, places=4)
        self.assertAlmostEqual(R.intact_rate(self.kb, 16, 3), 1.0)
        self.assertAlmostEqual(R.run(self.kb, self.qs, 16, 3)["accuracy"], 1.0)
        self.assertAlmostEqual(R.run(self.kb, self.qs, 16, 3, rewrite=False)["accuracy"], 0.8067, places=4)

    def test_versions_and_permissions(self):
        v = R.version_experiment(self.kb)
        self.assertEqual(v["n"], 106)
        self.assertAlmostEqual(v[False]["accuracy"], 0.0)
        self.assertAlmostEqual(v[False]["stale"], 102 / 106)
        self.assertAlmostEqual(102 / 106, 0.9623, places=4)
        self.assertAlmostEqual(v[True]["accuracy"], 103 / 106)
        self.assertAlmostEqual(103 / 106, 0.9717, places=4)
        self.assertAlmostEqual(v[True]["stale"], 0.0)
        p = R.permission_experiment(self.kb)
        self.assertEqual(p, {"public_no_filter": 1.0, "public_filtered": 0.0, "internal_filtered": 1.0,
                             "public_no_filter_answered": 1.0, "public_filtered_answered": 0.0,
                             "internal_filtered_answered": 1.0})
        self.assertAlmostEqual(29725 / 24470 - 1, 0.2148, places=4)

    def test_multi_hop(self):
        self.assertEqual(R.multi_hop(self.kb), {"one_step": 0.0, "two_step": 0.98, "first_hop": 0.98,
                                                "second_given_first": 1.0})

    def test_aggregation(self):
        a0 = R.aggregation(self.kb)
        self.assertEqual((min(a0["counts"]), max(a0["counts"]), sum(a0["counts"]) / len(a0["counts"])), (5, 18, 10))
        self.assertEqual((a0[256], a0[1024], a0[4096], a0["table"]), (0.0, 0.625, 0.7, 1.0))
        a3 = R.aggregation(self.kb, overlap=3)
        self.assertEqual((a3[256], a3[1024], a3[4096], a3["table"]), (0.0, 0.8, 1.0, 1.0))
        self.assertAlmostEqual(0.9638 ** 18, 0.5149, places=4)

    def test_faithfulness_and_decomposition(self):
        ab = R.run(self.kb, self.qs, 64, rewrite=False)
        fb = R.run(self.kb, self.qs, 64, rewrite=False, fallback_prior=True)
        self.assertEqual((ab["accuracy"], ab["answered"], ab["faithful"]), (0.735, 0.735, 1.0))
        self.assertAlmostEqual(fb["accuracy"], 0.805, places=4)
        self.assertAlmostEqual(fb["answered"], 1.0)
        self.assertAlmostEqual(fb["faithful"], 0.735, places=4)
        self.assertAlmostEqual(fb["reached"], 0.735, places=4)
        self.assertAlmostEqual(fb["acc_given_missed"], 0.2642, places=4)
        for r in (ab, fb):
            self.assertAlmostEqual(r["reached"] * r["acc_given_reached"] + (1 - r["reached"]) * r["acc_given_missed"],
                                   r["accuracy"], places=9)
        self.assertAlmostEqual(0.735 + 0.265 * 0.2642, 0.805, places=3)
        self.assertAlmostEqual(0.265 * 0.2642, 0.0700, places=4)
        self.assertAlmostEqual(fb["accuracy"] - ab["accuracy"], 0.07, places=9)

    def test_failure_analysis(self):
        base = R.failure_analysis(self.kb, 16, 0, 256, rewrite=False, latest=False, abstain=False)
        self.assertEqual(dict(base), {"correct": 374, "fact split by chunking": 100, "missed by retrieval": 68,
                                      "stale version": 58, "missing: answered anyway": 100})
        fixed = R.failure_analysis(self.kb, 128, 3, 256, rewrite=True, latest=True, abstain=True)
        self.assertEqual(dict(fixed), {"correct": 593, "missed by retrieval": 7, "missing: abstained": 100})
        self.assertEqual(sum(base.values()), 700)
        self.assertAlmostEqual(374 / 600, 0.6233, places=4)
        self.assertAlmostEqual(593 / 600, 0.9883, places=4)


if __name__ == "__main__":
    unittest.main()
