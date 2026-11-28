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
            self.assertEqual(f"{value:.{decimals}f}", printed)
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
        self.assertAlmostEqual(r["lloyd_true"] - r["lloyd_adc"], r["lloyd_err"], places=6)   # Lloyd: opposite sign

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


if __name__ == "__main__":
    unittest.main()
