"""Reproduce every number printed in Appendix F, P05 (document question-answering assistant). numpy and torch in
code/.venv. Deterministic experiments are cached (aiguide/memo.py); the two latency checks measure wall-clock time."""
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

DEPENDS = ["book/appendices/project-solutions/p05/vi.tex", "book/appendices/project-solutions/p05/en.tex"]
EXCLUSIVE = True                                         # measures wall-clock latency: run alone

ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p05/{lang}.tex").read_text(encoding="utf-8")
       for lang in ("vi", "en")}

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import project_p05 as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw, skip=("chain_latency", "m2_latency", "models", "encode", "encoder_record"))
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def num(x, d=3):
    return f"\\num{{{x:.{d}f}}}"


class Printed(unittest.TestCase):
    def printed(self, *strings):
        for s in strings:
            for lang, tex in TEX.items():
                self.assertIn(s, tex, msg=f"{s!r} missing in {lang}.tex")

    def close(self, got, want, d=3):
        self.assertAlmostEqual(got, want, delta=0.5 * 10 ** -d + 1e-12)
        self.printed(num(want, d))


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM0(Printed):
    @classmethod
    def setUpClass(cls):
        cls.r = P.m0_baseline()

    def test_metrics(self):
        r = self.r
        self.assertEqual((r["n_queries"], r["kinds"]), (400, {"sem": 300, "id": 100}))
        for name, (rec, rci, nd, nci) in {"tfidf": (0.521, (0.480, 0.563), 0.480, (0.440, 0.521)),
                                          "dense": (0.789, (0.748, 0.829), 0.757, (0.716, 0.797))}.items():
            self.close(r[name]["recall"], rec)
            self.close(r[name]["ndcg"], nd)
            for g, w in zip(r[name]["recall_ci"] + r[name]["ndcg_ci"], rci + nci):
                self.close(g, w)
        self.close(r["diff_ndcg"]["diff"], 0.278)
        for g, w in zip(r["diff_ndcg"]["ci"], (0.202, 0.350)):
            self.close(g, w)
        self.assertGreater(r["diff_ndcg"]["ci"][0], 0)
        self.close(r["diff_recall"]["diff"], 0.268)
        for g, w in zip(r["diff_recall"]["ci"], (0.196, 0.339)):
            self.close(g, w)
        for name, (s, i) in {"tfidf": (0.306, 1.0), "dense": (0.989, 0.061)}.items():
            self.close(r[name]["by_kind"]["sem"], s)
            self.close(r[name]["by_kind"]["id"], i)

    def test_version_pinning(self):
        bench, bi, _ = P_raw.models(0)
        enc = P_raw.encoder_record(bi)
        self.assertEqual(len(enc["version"]), 12)
        D = P_raw.encode(bi, [d["toks"] for d in bench.test_docs[:50]])
        index = {"model": enc["model"], "version": enc["version"], "vectors": D}
        self.assertEqual(P_raw.pinned_search(index, enc, D[:3], k=1)[:, 0].tolist(), [0, 1, 2])
        import copy
        from aiguide import retrieval as R
        tuned = R.train_biencoder(bench.pairs[:64], steps=1, batch=8, model=copy.deepcopy(bi))
        enc2 = P_raw.encoder_record(tuned)
        self.assertNotEqual(enc2["version"], enc["version"])
        with self.assertRaises(ValueError):
            P_raw.pinned_search(index, enc2, D[:3])


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM1(Printed):
    @reference_numbers
    def test_validation(self):
        v = P.m1_validation()
        self.close(v["bm25"]["all"][2], 0.568)
        self.close(v["dense"]["all"][2], 0.757)
        self.close(v["dense"]["id"][2], 0.069)
        self.close(v["bm25"]["id"][2], 0.996)
        self.close(v["rrf"]["all"][2], 0.542)
        for a, w in ((0.1, 0.828), (0.2, 0.834), (0.3, 0.802), (0.5, 0.685)):
            self.close(v[f"z{a}"]["all"][2], w)
        self.assertEqual(v["best_alpha"], 0.2)
        for d, w in ((20, 0.938), (50, 0.948), (100, 0.934)):
            self.close(v[f"rerank{d}"]["all"][2], w)
        self.assertEqual(max((20, 50, 100), key=lambda d: v[f"rerank{d}"]["all"][2]), 50)

    @reference_numbers
    def test_test_set(self):
        t = P.m1_test()
        self.close(t["recall50"]["all"], 0.998)
        self.close(t["recall50"]["sem"], 1.000)
        self.close(t["recall50"]["id"], 0.990)
        for k, w in (("all", 0.948), ("sem", 0.934), ("id", 0.990)):
            self.close(t["final"][k][2], w)
        for k, w in (("all", 0.556), ("sem", 0.408), ("id", 1.000)):
            self.close(t["bm25"][k][2], w)
        self.close(t["diff"]["diff"], 0.392)
        for g, w in zip(t["diff"]["ci"], (0.350, 0.433)):
            self.close(g, w)
        self.assertGreater(t["diff"]["ci"][0], 0)

    def test_latency_budget(self):
        lat = P_raw.chain_latency()
        for depth, p95 in lat.items():
            self.assertLess(p95, 100.0, msg=f"depth {depth}")
        self.printed("$100$ ms")


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM2(Printed):
    def test_recall(self):
        r = P.m2_recall()
        self.assertEqual((r["n"], r["d"]), (2000, 64))
        for key, (rec, dist) in {("ivf", 1): (0.612, 97.5), ("ivf", 4): (0.876, 291.6), ("ivf", 8): (0.949, 544.9),
                                 ("hnsw", 10): (0.988, 182.2), ("hnsw", 80): (0.9995, 689.5)}.items():
            self.close(r[key][0], rec, 4 if rec == 0.9995 else 3)
            self.close(r[key][1], dist, 1)
        self.close(r[("hnsw", 40)][0], 0.9995, 4)
        self.close(r[("hnsw", 40)][1], 414.2, 1)
        self.assertLess(r[("ivf", 8)][0], 0.95)

    def test_permissions(self):
        r = P.m2_permissions()
        self.assertEqual((r["forbidden"], r["allowed"], r["leaks"], r["self_hits"]), (797, 1203, 0, 0))
        self.assertEqual(r["unfiltered_leaks"], 3644)
        self.close(r["recall"], 0.9995, 4)
        self.printed("$797$", "\\num{1203}", "\\num{3644}")

    def test_memory(self):
        r = P.m2_memory()
        self.assertEqual(round(r["estimate"]), 776533)
        self.assertEqual(r["raw"], 512000)
        self.assertEqual(round(r["links_est"]), 264533)
        self.assertEqual((r["measured"], r["links_measured"]), (725860, 213860))
        self.close(100 * (r["ratio"] - 1), 7.0, 1)
        self.close(r["scale_bytes"] / 1e6, 388.3, 1)
        self.printed("\\num{776533}", "\\num{725860}", "\\num{512000}", "\\num{264533}", "\\num{213860}")

    def test_latency_budget(self):
        self.assertLess(P_raw.m2_latency(), 20.0)
        self.printed("$20$ ms")


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM3(Printed):
    def test_prompts_and_mcnemar(self):
        r = P.m3_experiment()
        self.assertEqual(r["n"], 600)
        for name, (first, two, three, acc, ver) in {"A": (559, 38, 3, 0.9883, "f61eb4d30d45"),
                                                    "B": (544, 54, 2, 0.9933, "e2fd2be75946")}.items():
            self.assertEqual(r[name]["valid"], 1.0)
            self.assertEqual(r[name]["foreign"], 0)
            self.assertEqual(r[name]["attempts"], {1: first, 2: two, 3: three})
            self.close(r[name]["accuracy"], acc, 4)
            self.assertEqual(r[name]["version"], ver)
            self.printed(f"${first}$", f"${two}$", ver)
        self.assertEqual((r["b"], r["c"]), (0, 3))
        self.close(r["p"], 0.25, 2)
        self.assertEqual(r["n_min"], 310)
        self.assertLess(P_raw.mcnemar_power(300, 0.01, 0.05), 0.8)
        self.close(r["power"][600], 0.983)
        self.printed("$310$", "standin-extractive-1", "$b = 0$", "$c = 3$")


@unittest.skipUnless(HAVE, "needs numpy")
class TestM4M5(Printed):
    @classmethod
    def setUpClass(cls):
        cls.m4 = P.m4_experiment()

    def test_layers(self):
        r = self.m4
        self.assertEqual((r["n"], r["unanswerable"], r["answered"]), (900, 200, 693))
        self.close(100 * r["unanswerable"] / r["n"], 22.2, 1)
        self.close(r["R"], 0.990)
        self.close(r["a_in"], 1.000)
        self.close(r["accuracy"], 0.990)
        self.close(r["faithful"], 1.000)
        self.close(r["citation_precision"], 0.991)
        self.close(r["refusal"], 1.000)
        self.assertEqual(r["bad_meta"], 0)
        self.assertEqual(r["table"], {"correct": 693, "missed by retrieval": 7, "refused correctly": 200})
        self.assertEqual(r["wrong_unassigned"], 0)
        self.printed("$693$", "$200$", "$7$")

    def test_size_topics(self):
        s = P.m5_size_and_topics(self.m4)
        self.close(s["accuracy"], 0.9922, 4)
        self.assertEqual(s["n_needed"], 33)
        self.close(s["half_clustered"], 0.0065, 4)
        self.close(s["half_naive"], 0.0057, 4)
        self.assertLessEqual(s["half_clustered"], 0.03)
        for g, w in zip(s["ci"], (0.986, 0.999)):
            self.close(g, w)
        want = {"warranty": (315, 317, 0.977, 0.998), "returns": (278, 283, 0.959, 0.992),
                "battery": (100, 100, 0.963, 1.000), "discount-public": (100, 100, 0.963, 1.000),
                "discount-internal": (100, 100, 0.963, 1.000)}
        for kind, (k, n, lo, hi) in want.items():
            got = s["topics"][kind]
            self.assertEqual(got[:2], (k, n))
            self.close(got[2][0], lo)
            self.close(got[2][1], hi)
            self.printed(f"${k}/{n}$")

    def test_raters_and_judge(self):
        r = P.m5_report(self.m4)
        self.assertEqual(r["pool"], 300)
        self.close(r["pool_faithful"], 0.847)
        for v, (po, k, lo, hi) in {1: (0.743, 0.324, 0.199, 0.440), 2: (0.917, 0.720, 0.614, 0.817)}.items():
            self.close(r["raters"][v]["p_o"], po)
            self.close(r["raters"][v]["kappa"], k)
            self.close(r["raters"][v]["kappa_ci"][0], lo)
            self.close(r["raters"][v]["kappa_ci"][1], hi)
        self.assertGreaterEqual(r["raters"][2]["kappa"], 0.6)
        self.assertEqual(r["human_errors"], 1)
        j, b = r["current"], r["baseline"]
        self.close(j["se"], 0.929)
        self.close(j["sp"], 0.894)
        for g, w in zip(j["se_ci"] + j["sp_ci"], (0.890, 0.955, 0.774, 0.954)):
            self.close(g, w)
        self.assertEqual((j["n_pos"], j["n_neg"]), (253, 47))
        self.close(j["se"] + j["sp"], 1.822)
        self.assertGreaterEqual(j["se"] + j["sp"], 1.5)
        self.close(b["observed"], 0.723)
        self.close(b["corrected"], 0.750)
        for g, w in zip(b["ci"], (0.685, 0.809)):
            self.close(g, w)
        self.close(b["true_rate"], 0.720)
        self.assertTrue(b["ci"][0] <= b["true_rate"] <= b["ci"][1])
        self.assertEqual(j["n_eval"], 693)
        self.close(j["observed"], 0.965)
        self.assertEqual(j["corrected"], 1.0)
        for g, w in zip(j["ci_raw"], (1.005, 1.090)):
            self.close(g, w)
        self.printed("$253$", "$47$")

    def test_gate(self):
        p = P.m5_success_probs()
        g = P.m5_gate(p)
        self.close(g["mean"], 0.9918, 4)
        self.close(g["var"], 0.0078, 4)
        self.close(g[0.0][0], 0.000)
        self.close(g[0.0][1][1], 0.002)
        self.close(g[0.05][0], 1.000)
        self.close(g[0.05][1][0], 0.998)
        self.assertLessEqual(g[0.0][0], 0.05)
        self.assertGreaterEqual(g[0.05][0], 0.8)
        self.printed("\\num{2000}")


if __name__ == "__main__":
    unittest.main()
