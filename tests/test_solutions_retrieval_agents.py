"""Appendix E, part retrieval-agents: every number printed in the solutions is recomputed and found in vi and en."""
import re
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/solutions/retrieval-agents/vi.tex", "book/appendices/solutions/retrieval-agents/en.tex"]

ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/solutions/retrieval-agents/{lang}.tex").read_text(encoding="utf-8")
       for lang in ("vi", "en")}

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
    from aiguide import solutions_retrieval_agents as S
except ImportError:  # pragma: no cover
    S = None


from decimal import ROUND_HALF_UP, Decimal  # noqa: E402


class Printed(unittest.TestCase):
    def num(self, value, printed, wrap=True):
        """`printed` is the string as typeset; it must equal value rounded to its own decimals, in both files."""
        mant = printed
        if "e" in printed:
            m, e = printed.split("e")
            decimals = len(m.split(".")[1]) if "." in m else 0
            self.assertEqual(f"{value:.{decimals}e}".replace("e+", "e").replace("e0", "e"), printed)
        else:
            decimals = len(mant.split(".")[1]) if "." in mant else 0
            # Several results are exact decimals ending in 5 (95/400 = 0.2375, 0.5175, 70.05, 0.9985): at such a tie the text may
            # have been rounded half up or by Python's float formatting (0.2375 -> 0.237). Both are accepted at a tie, and only there.
            exact = Decimal(repr(round(float(value), 9)))
            candidates = {f"{value:.{decimals}f}", str(exact.quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP))}
            self.assertIn(printed, candidates)
        token = f"\\num{{{printed}}}" if wrap else f"${printed}$"
        for lang, text in TEX.items():
            self.assertIn(token, text, f"{token} missing from {lang}.tex")


@unittest.skipIf(S is None, "needs numpy and torch")
class TestInformationRetrieval(Printed):
    def test_c1_bm25(self):
        r = S.information_retrieval_c1()
        self.num(r["idf_sum_d1"], "2.901666")
        self.assertAlmostEqual(r["b0"]["frac"], 1.0)
        self.num(r["b0"]["d1"], "2.9017")
        self.num(r["b0"]["d3"], "0.9400")
        self.num(r["k2"]["norm"], "2.075")
        self.num(r["k2"]["frac"], "0.975610")
        self.num(r["k2"]["d1"], "2.8309")
        self.num(r["k2"]["d3"], "0.9171")
        for key in ("b0", "k2"):
            self.assertEqual(r[key]["ranking"], [0, 2, 1])
            self.assertEqual(r[key]["d2"], 0.0)

    def test_c2_rrf(self):
        r = S.information_retrieval_c2()
        self.assertEqual(r["order1"], list("ACBED"))
        self.assertEqual(r["order60"], list("ACBED"))
        for d, s in (("A", "0.833333"), ("B", "0.533333"), ("C", "0.75"), ("D", "0.2"), ("E", "0.25")):
            self.num(r["k1"][d], s)
        self.num(r["k60"]["A"], "0.032522")
        self.num(r["k60"]["D"], "0.015625")
        self.num(r["ratio1"], "4.1667")
        self.num(r["ratio60"], "2.0814")
        self.num(r["recall3"], "0.5")
        self.num(r["dcg3"], "0.630930")
        self.num(r["idcg3"], "1.630930")
        self.num(r["ndcg3"], "0.3869")

    def test_c3_zscore(self):
        r = S.information_retrieval_c3()
        self.assertAlmostEqual(r["z_one"], r["formula_one"], places=9)
        self.assertAlmostEqual(r["z_two"], r["formula_two"], places=9)
        self.num(r["formula_two"], "31.6")
        self.num(r["formula_one"], "44.7")


@unittest.skipIf(S is None, "needs numpy and torch")
class TestVectorSearch(Printed):
    def test_c1_memory(self):
        r = S.vector_search_c1()
        self.assertEqual(r["raw32"], 7_680_000_000)
        self.assertEqual(r["raw16"], 3_840_000_000)
        self.num(r["raw32"] / 1e9, "7.68")
        self.num(r["raw16"] / 1e9, "3.84")
        self.num(r["raw32"], "7.68e9")
        self.num(r["raw16"], "3.84e9")
        self.num(r["links"], "6.61e8")
        self.num(r["links"] / 1e9, "0.661")
        self.num(r["codes"], "2.4e8")
        self.num(r["codes"] / 1e9, "0.24")
        self.num(r["codebooks"], "393216")
        self.num(r["hnsw_total_gb"], "8.34")
        self.assertEqual(r["pq_ratio"], 32)

    def test_c2_pq(self):
        r = S.vector_search_c2()
        self.assertEqual(r["x"]["code"], [1, 0])
        self.assertEqual(r["y"]["code"], [0, 1])
        self.num(r["y"]["seg1"][0], "0.05")
        self.num(r["y"]["seg1"][1], "1.45")
        self.assertAlmostEqual(r["y"]["adc"], 3.0)
        self.assertAlmostEqual(r["x"]["adc"], 1.0)
        self.num(r["y"]["true"], "2.10")
        self.num(r["x"]["true"], "1.50")
        self.num(r["y"]["true"] - r["x"]["true"], "0.60")

    def test_c3_levels(self):
        r = S.vector_search_c3()
        self.num(r["expected"][0], "31250")
        self.num(r["expected"][1], "976.6")
        self.num(r["expected"][2], "30.5")
        self.num(r["expected"][3], "0.95")
        self.num(r["lnN"], "13.8155")
        self.num(r["lnM"], "3.4657")
        self.num(r["levels"], "3.99")
        self.num(r["top_exact"], "3.65")
        self.num(r["p_level4"], "0.615")
        self.num(r["layers_with_0"], "4.6")


@unittest.skipIf(S is None, "needs numpy and torch")
class TestRag(Printed):
    def test_c1_split(self):
        r = S.rag_c1()
        self.num(r["intact128"], "0.9141")
        self.num(r["intact512"], "0.9785")
        self.assertEqual(r["overlap"], 11)
        self.num(r["growth"], "1.094")

    def test_c2_citations(self):
        r = S.rag_c2()
        self.num(r["before"][0], "0.6667")
        self.assertEqual(r["before"][1], 1.0)
        self.assertEqual(r["after"], (1.0, 1.0))

    def test_c3_decomposition(self):
        r = S.rag_c3()
        self.num(r["base"], "0.775")
        self.num(r["R95"], "0.8125")
        self.num(r["ain90"], "0.82")
        self.num(r["gain_R"], "0.0375")
        self.num(r["gain_ain"], "0.045")


@unittest.skipIf(S is None, "needs numpy and torch")
class TestAgents(Printed):
    def test_c1_loop(self):
        r = S.agents_c1()
        self.assertAlmostEqual(r["S33"], r["open"])
        self.num(r["S33"], "0.614125")
        self.num(r["S33"], "0.6141")
        self.num(r["S34"], "0.7984")
        self.assertAlmostEqual(r["S34"], 0.85 ** 3 * 1.3)
        self.num(r["ratio"], "0.944444")
        self.num(r["limit"], "0.8424")
        self.num(r["gain4"], "0.1842")
        self.num(r["gain_inf"], "0.2283")
        self.num(r["silent_gap"], "0.1576")

    def test_c2_threshold(self):
        r = S.agents_c2()
        self.assertAlmostEqual(r["tau1"], 500)
        self.assertAlmostEqual(r["tau4"], 125)
        self.assertTrue(r["rule_ok"])

    def test_c3_passk(self):
        r = S.agents_c3()
        self.num(r["pass2"], "0.4667")
        self.num(r["pass5"], "0.0833")
        self.num(r["pow2"], "0.49")
        self.num(r["pow5"], "0.1681")


@unittest.skipIf(S is None, "needs numpy and torch")
class TestWorkflowAutomation(Printed):
    def test_c1_lead_time(self):
        r = S.workflow_automation_c1()
        self.num(r["base"], "1425")
        self.num(r["L"], "1370")
        self.num(100 * r["eta"], "1.09")
        self.num(100 * r["cut"], "3.9")
        self.num(r["LA"], "1302")
        self.num(r["LB"], "636.16")

    def test_c2_orchestration(self):
        r = S.workflow_automation_c2()
        self.num(r["q"], "0.598737")
        self.num(1 - r["q"], "0.401263")
        self.num(r["pq"], "0.0299368")
        self.num(r["restart"], "13.40")
        self.num(r["durable"], "10.53")
        self.num(r["extra"], "2.877")
        self.num(r["cost_even"], "86.32")
        self.num(r["cost_first"], "160.63")
        self.num(r["cost_last"], "16.91")
        self.num(r["duplicates"], "3.40")

    def test_c3_audit(self):
        r = S.workflow_automation_c3()
        self.num(r["ln05"], "-2.9957")
        self.num(r["ln01"], "-4.6052")
        expected = {0.02: (149, 228, "148.3", "227.9", "230.3"), 0.005: (598, 919, "597.6", "918.7", "921.0"),
                    0.001: (2995, 4603, "2994.2", "4602.9", "4605.2")}
        for r0, (n95, n99, raw95, raw99, rule99) in expected.items():
            self.assertEqual(r[r0]["n95"], n95)
            self.assertEqual(r[r0]["n99"], n99)
            self.num(r[r0]["raw95"], raw95)
            self.num(r[r0]["raw99"], raw99)
            self.num(r[r0]["rule99"], rule99)
        for text in TEX.values():
            for s in ("149", "228", "598", "919", r"\num{2995}", r"\num{4603}", "150", "600", r"\num{3000}"):
                self.assertIn(s, text)


# ============================================== [N] exercises
@unittest.skipIf(S is None, "needs numpy and torch")
class TestAdvanced(Printed):
    def has(self, *strings):
        for s in strings:
            for lang, text in TEX.items():
                self.assertIn(s, text, f"{s} missing from {lang}.tex")

    def test_ir_n1_rsj_sign(self):
        r = S.information_retrieval_n1()
        self.num(r["rsj"], "-0.4050")
        self.num(r["bm25"], "0.5110")
        self.assertAlmostEqual(r["bm25"], r["closed"], places=12)
        N = 1000
        for n in range(N + 1):   # negative iff n > N/2; the 1+ form positive and strictly decreasing
            self.assertEqual(S.rsj_idf(N, n) < 0, n > N / 2)
            self.assertGreater(S.bm25_idf(N, n), 0)
            if n:
                self.assertLess(S.bm25_idf(N, n), S.bm25_idf(N, n - 1))
        self.assertAlmostEqual(S.rsj_idf(N, N // 2), 0.0)

    def test_ir_n2_pooling(self):
        import math
        r = S.information_retrieval_n2()
        self.assertEqual(r["m"], 5)
        self.num(r["miss"][4], "0.0625")
        self.num(r["miss"][5], "0.03125")
        self.num(math.log(0.5), "-0.6931")
        self.num(math.log(0.05), "-2.9957")
        self.num(math.log(0.05) / math.log(0.5), "4.32")
        self.num(1 / (1 - r["miss"][5]), "1.032")
        self.num(r["miss"][2], "0.25")
        self.num(r["hetero5"], "0.295")
        self.assertGreater(r["hetero5"], r["miss"][5])            # Jensen
        self.assertAlmostEqual(r["hetero5"] / r["miss"][5], 9.448, places=3)
        for s in ("1.000", "0.408", "0.061", "0.989", "0.001"):
            self.has(f"\\num{{{s}}}")

    def test_vs_n1_levels(self):
        r = S.hnsw_levels()
        self.num(r["mean"], "0.0668")
        self.num(r["E"], "0.0667")
        self.assertAlmostEqual(r["E"], 1 / 15)
        self.assertAlmostEqual(r["factor"], 1 / 30)
        for L, v in r["tail"].items():
            self.assertAlmostEqual(v, 16 ** -L, delta=0.002)
        self.has(r"\num{200000}")

    def test_vs_n2_pq_bias(self):
        r = S.pq_bias()
        m = r["model"]
        self.assertAlmostEqual(m["gap"], m["Ee2"], delta=0.03)        # E[ADC] - true = E||e||^2 under the model
        self.assertAlmostEqual(r["lloyd_true"] - r["lloyd_adc"], r["lloyd_err"], places=6)   # n2 as stated: E true - E ADC = E e^2

    def test_rag_n1_overlap(self):
        for c, f, o in ((128, 12, 0), (128, 12, 5), (64, 12, 4), (16, 4, 2), (128, 12, 10)):
            self.assertAlmostEqual(S.split_overlap(c, f, o), S.split_enumerated(c, f, o))
        self.assertEqual(S.split_enumerated(128, 12, 11), 0.0)
        self.num(S.split_overlap(128, 12, 0), "0.0859")
        self.num(S.split_overlap(128, 12, 5), "0.0488")
        self.assertAlmostEqual(S.split_overlap(128, 12, 5), 6 / 123)

    def test_rag_n2_counting(self):
        r = S.rag_n2()
        counts = r["counts"]
        self.assertEqual((min(counts), max(counts), len(counts)), (5, 18, 40))
        self.assertEqual(sum(n <= 16 for n in counts), 37)
        self.assertEqual(r["model"][256], 0.0)
        self.num(r["model"][1024], "0.6575")
        self.num(r["model"][4096], "0.6971")
        self.num(40 * r["model"][1024], "26.30")
        self.num(40 * r["model"][4096], "27.88")
        self.assertEqual(r["observed"], {256: 0.0, 1024: 0.625, 4096: 0.7})
        self.assertEqual(r["realized"], {256: 0, 1024: 26, 4096: 28})
        self.num(r["q5"], "0.8316")
        self.num(r["q18"], "0.5149")
        self.assertEqual(S.rag_n2_mismatch(), [(1024, "s29", 16, 16, 14)])
        self.has(r"\num{0.625}", r"\num{0.7}", "s29")

    def test_agents_n1_unlimited(self):
        r = S.agents_n1()
        self.num(r["S"], "0.8488")
        self.assertAlmostEqual(r["S"], r["S_rec"], places=12)
        self.num(r["E"], "5.376")
        self.num(r["sim_E"], "5.376")
        self.num(r["sim_E_ok"], "5.376")
        self.assertAlmostEqual(r["sim_S"], r["S"], delta=0.003)
        self.has(r"\num{0.93}")

    def test_agents_n2_reviewer_misses(self):
        r = S.agents_n2()
        self.num(r["tau"], "133.3")
        self.num(r["cost_tau"], "1.134")
        self.num(r["cost_100"], "1.152")
        self.num(r["cost_none"], "1.325")
        self.num(100 * r["share_100"], "18.0")
        self.num(100 * r["share_tau"], "11.4")
        self.assertEqual(r["grid_best"], 133)
        self.assertAlmostEqual(r["tau_half"], 200)
        self.assertLess(r["cost_tau"], r["cost_100"])
        self.has(r"\num{20000}")

    def test_wf_n1_restart(self):
        for k in range(1, 12):
            for p in (0.01, 0.05, 0.3, 0.7):
                r = S.restart_calls(k, p)
                self.assertAlmostEqual(r["total"], r["closed"], places=9)
                self.assertAlmostEqual(r["closed"], r["sum_form"], places=9)
                if k == 1:
                    self.assertAlmostEqual(r["closed"], r["durable"])
                else:
                    self.assertGreater(r["closed"], r["durable"])
        r = S.restart_calls(10, 0.05)
        self.num(r["fail_len"], "5.079")
        self.num((1 - r["q"]) / r["q"], "0.6702")
        self.num(r["total"], "13.40")

    def test_wf_n2_threshold(self):
        r = S.workflow_automation_n2()
        self.num(r["theta"], "0.96")
        self.num(r["numeric"], "0.9600")
        c = r["costs"]
        self.num(c[0.9], "2.275")
        self.num(c[r["theta"]], "1.899")
        self.num(c[0.99], "1.971")
        self.num(c[1.0], "2.000")
        self.assertTrue(all(c[r["theta"]] <= v for v in c.values()))

    def test_wf_n3_drain_waits(self):
        r = S.drain_waits()
        self.assertAlmostEqual(r["W0"], 30)
        self.assertAlmostEqual(r["Wend"], 0, places=9)
        self.assertAlmostEqual(r["slope"], 1 / 6)
        self.assertAlmostEqual(r["window"], 180)
        self.assertAlmostEqual(r["mean"], 15, places=6)
        self.assertAlmostEqual(r["mean_closed"], 15)
        self.assertAlmostEqual(30 - r["slope"] * 30, 25)        # arriving when the system comes back
        self.assertAlmostEqual(100 * r["window"], 18000)
        self.has("$180$", "$15$", "$25$", r"\num{18000}", "30 - t/6")


# ================================================================ [A] exercises
if S is not None:
    from aiguide.memo import memo_module
    from aiguide.refplatform import reference_numbers
    SM = memo_module(S)                      # experiments that train models are cached on disk, see aiguide/memo.py
else:  # pragma: no cover
    def reference_numbers(f):
        return f


class PrintedA(Printed):
    def tok(self, *tokens):
        for t in tokens:
            for lang, text in TEX.items():
                self.assertIn(t, text, f"{t} missing from {lang}.tex")

    def ints(self, *values):
        self.tok(*(f"${v}$" for v in values))


@unittest.skipIf(S is None, "needs numpy and torch")
class TestRetrievalAgentsA(PrintedA):
    @reference_numbers
    def test_ir_a1_pooling(self):
        r = SM.information_retrieval_a1()
        p, u = r["pooled"], r["unjudged"]
        self.assertEqual(p["queries_kept"], 309)
        self.ints(309)
        self.num(p["bm25"][0], "0.719")
        self.num(p["bm25"][1], "0.850")
        self.num(p["rerank"][0], "0.949")
        self.num(p["rerank"][1], "0.822")
        self.assertGreater(p["bm25"][1], p["rerank"][1])
        self.assertEqual(u["bm25"], 0.0)
        self.num(100 * u["zfusion"], "42.6")
        self.num(100 * u["rerank"], "70.1")

    @reference_numbers
    def test_ir_a2_depth(self):
        r = SM.information_retrieval_a2()
        for d, v in ((10, "0.883"), (20, "0.918"), (30, "0.938"), (50, "0.948"), (100, "0.932")):
            self.num(r[d]["ndcg"], v)
            self.assertEqual(r[d]["pairs"], d)
        self.num(r["fused"], "0.834")
        self.num(r[50]["ndcg"] - r[20]["ndcg"], "0.030")
        for v in ("0.88", "0.92", "0.95", "0.93"):
            self.tok(f"\\num{{{v}}}")
        best = max((d for d in (10, 20, 50, 100) if d <= 30), key=lambda d: r[d]["ndcg"])
        self.assertEqual(best, 20)

    @reference_numbers
    def test_ir_a3_two_alphas(self):
        r = SM.information_retrieval_a3()
        self.assertEqual((r["alpha_oov"], r["alpha_other"]), (0.7, 0.0))
        self.num(r["alpha_oov"], "0.7")
        self.num(r["all"], "0.992")
        self.num(r["sem"], "0.989")
        self.assertEqual(r["id"], 1.0)
        self.assertEqual(r["oov_by_kind"], {"sem": 0, "id": 100})
        self.assertEqual(r["n_oov_val"], 100)
        for v in ("0.834", "0.865", "0.743", "0.061"):
            self.tok(f"\\num{{{v}}}")

    def test_vs_a1_drift(self):
        r = S.vector_search_a1()
        d = r["drift"]
        self.num(d[("stale", 4)][0], "0.937")
        self.num(d[("stale", 4)][1], "0.514")
        self.num(d[("retrained", 4)][1], "0.964")
        self.num(d[("stale", 8)][1], "0.681")
        self.assertEqual(d["max_list"], (289, 222))
        self.assertEqual(d["new_queries"], 42)
        self.assertEqual(r["lists_mostly_new"], 9)
        self.assertAlmostEqual(r["new_in_mixed"], 0.96)
        self.ints(289, 222, 42, 9, "96\\%")

    @reference_numbers
    def test_vs_a2_curves(self):
        r = SM.vector_search_a2()
        self.assertEqual((r["dim"], r["raw_bytes"]), (64, 512000))
        for p, (rec, cost) in {1: ("0.620", 91), 2: ("0.782", 135), 4: ("0.863", 224), 8: ("0.936", 402),
                               16: ("0.982", 761)}.items():
            self.num(r["ivf"][p][0], rec)
            self.assertEqual(round(r["ivf"][p][1]), cost)
        table = {8: [("0.942", 121), ("0.976", 169), ("0.994", 263), ("0.998", 447), ("0.999", 758)],
                 16: [("0.988", 182), ("0.998", 262), ("1.000", 414), ("1.000", 690), ("1.000", 1080)],
                 32: [("0.998", 302), ("1.000", 436), ("1.000", 665), ("1.000", 1026), ("1.000", 1437)]}
        for M, row in table.items():
            for ef, (rec, cost) in zip((10, 20, 40, 80, 160), row):
                self.num(r["hnsw"][M][ef][0], rec)
                self.assertEqual(round(r["hnsw"][M][ef][1]), cost)
                self.tok(f"/ ${cost}$" if cost < 1000 else f"/ $\\num{{{cost}}}$")
        for M, links, kb in ((8, 27750, "111"), (16, 53465, "214"), (32, 105427, "422")):
            self.assertEqual(r["hnsw"][M]["links"], links)
            self.num(links, str(links))
            self.num(4 * links / 1000, kb)

    @reference_numbers
    def test_vs_a3_filter_rule(self):
        r = SM.vector_search_a3()
        self.assertAlmostEqual(r["s_star"], 0.13)
        self.num(r["s_star"], "0.13")
        rows = r["rows"]
        for s, (n, rec) in {0.5: (4953, "0.995"), 0.2: (1999, "0.983"), 0.15: (1518, "0.973"), 0.13: (1317, "0.956"),
                            0.12: (1210, "0.931"), 0.1: (1012, "0.868"), 0.05: (505, "0.518"), 0.01: (98, "0.103")}.items():
            self.assertEqual(rows[s]["allowed"], n)
            self.num(rows[s]["post_recall"], rec)
        for s, x in rows.items():
            self.assertGreaterEqual(x["rule_recall"], 0.95)
            if x["rule"] == "post":
                self.assertEqual(round(x["post_cost"]), 700)
        self.num(700 / 10000, "0.07")
        self.ints(700)

    def test_rag_a2_budgets(self):
        r = SM.rag_a2()
        table = {16: [("0.598", "0.833"), ("0.738", "0.833"), ("0.833", "0.833"), ("0.833", "0.833")],
                 32: [("0.625", "0.910"), ("0.778", "0.910"), ("0.890", "0.910"), ("0.910", "0.910")],
                 64: [("0.548", "0.935"), ("0.735", "0.948"), ("0.902", "0.960"), ("0.960", "0.960")],
                 128: [("0.517", "0.970"), ("0.698", "0.972"), ("0.922", "0.977"), ("0.978", "0.982")],
                 256: [None, ("0.627", "0.987"), ("0.883", "0.987"), ("0.987", "0.988")]}
        for c, row in table.items():
            for b, cell in zip((128, 256, 512, 1024), row):
                if cell is None:
                    self.assertNotIn(c, r[b])
                    continue
                self.num(r[b][c]["raw"], cell[0])
                self.num(r[b][c]["rewrite"], cell[1])
                self.assertEqual(r[b][c]["raw"], r[b][c]["reached_raw"])
        self.assertEqual([r[b]["best_raw"] for b in (128, 256, 512, 1024)], [32, 32, 128, 256])

    def test_rag_a3_conflicts(self):
        r = S.rag_a3()
        self.assertEqual((r["chunks"], r["flagged"], r["true"], r["tp"]), (3130, 206, 206, 206))
        self.assertEqual((r["precision"], r["recall"]), (1.0, 1.0))
        self.assertEqual((r["products_flagged"], r["products_updated"]), (103, 106))
        self.assertEqual(r["product_precision"], 1.0)
        self.num(r["product_recall"], "0.972")
        self.num(3130, "3130")
        self.ints(206, 103, 106, 128)

    def test_a1_double_refund(self):
        r = S.agents_a1()
        self.assertEqual(r["old"]["refunded"], 160)
        self.assertTrue(all("ok" in x for x in r["old"]["replies"]))
        self.assertEqual(r["new"]["refunded"], 80)
        self.assertEqual(r["new"]["replies"][1], {"error": "amount must equal the refundable balance"})
        self.ints(80, 160)
        self.tok("test\\_a1\\_double\\_refund")

    def test_agents_a2_hybrid(self):
        r = S.agents_a2()
        self.num(r["wf_ok"], "0.931")
        self.num(r["ag_ok"], "0.868")
        self.num(r["ag_calls"], "4.66")
        self.num(r["unseen_calls"], "6.45")
        self.num(r["workflow"]["resolved"], "0.745")
        self.num(r["workflow"]["calls"], "1.8")
        self.num(r["agent"]["resolved"], "0.815")
        self.num(r["agent"]["calls"], "5.02")
        self.num(r["hybrid"]["resolved"], "0.859")
        self.num(r["hybrid"]["calls"], "3.03")
        self.num(0.8 * 2, "1.6")
        self.assertGreater(r["hybrid"]["resolved"], r["agent"]["resolved"])

    @reference_numbers
    def test_agents_a3_memory(self):
        r = SM.agents_a3()
        for key, vals in (("bm25", ("0.253", "0.260", "0.238", "0.188", "0.165")),
                          ("bm25_k3", ("0.463", "0.453", "0.460", "0.358", "0.333")),
                          ("expanded", ("0.950", "0.958", "0.948", "0.958", "0.918")),
                          ("summary", ("0.7204", "0.2694", "0.1398", "0.0377", "0.0073"))):
            for age, v in zip((10, 40, 60, 100, 150), vals):
                self.num(r[key][age], v)
        self.num(0.95, "0.95")

    def test_wf_a1_claims(self):
        r = S.workflow_automation_a1()
        self.num(100 * r[0.8]["auto"], "70.15")
        self.num(100 * r[0.8]["auto_error"], "6.86")
        self.num(100 * r[0.8]["auto_rate"], "9.8")
        self.num(100 * r[0.8]["human_rate"], "29.9")
        self.num(100 * r[0.8]["blind"], "7.45")
        from aiguide.workflows import audit_size
        self.assertEqual(audit_size(0.03), 99)
        self.ints(99)

    def test_wf_a2_beta(self):
        r = S.workflow_automation_a2()
        self.assertEqual((r["n_worst"], r["n_beta"], r["n_sep"]), (385, 323, 57))
        self.num(r["break_even"], "0.091")
        self.num(r["b0"], "0.046")
        self.ints(385, 323, 57)

    @reference_numbers
    def test_wf_a3_warmup(self):
        r = S.workflow_automation_a3()
        self.assertAlmostEqual(r["fluid"], 222)
        self.assertAlmostEqual(r["base_fluid"], 150)
        self.assertEqual(round(r["base_sim"]["drain"]), 156)
        self.num(r["sim"]["drain"], "232.1")
        self.assertEqual(round(r["sim"]["peak"], -1), 3270)
        self.num(round(r["sim"]["peak"]), "3275")
        self.assertAlmostEqual(r["warm_net"], -4)
        self.assertAlmostEqual(r["backlog_after_warm"], 3240)
        self.num(r["mu_fluid"], "187.5")
        self.num(r["mu_sim"], "188.5")
        self.num(r["drain_at_mu"], "59.55")
        self.assertEqual(round(100 * 100 / r["mu_fluid"]), 53)
        self.ints(222, 96, "53\\%")


if __name__ == "__main__":
    unittest.main()
