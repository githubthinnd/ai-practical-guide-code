"""Appendix E, part trustworthy-ai: every number printed in the solutions is recomputed and found in vi and en."""
import math
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/solutions/trustworthy-ai/vi.tex", "book/appendices/solutions/trustworthy-ai/en.tex"]

ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/solutions/trustworthy-ai/{lang}.tex").read_text(encoding="utf-8")
       for lang in ("vi", "en")}

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    import torch  # noqa: F401
    from aiguide import solutions_trustworthy_ai as S
except ImportError:  # pragma: no cover
    S = None


class Printed(unittest.TestCase):
    def num(self, value, printed, wrap=True):
        """`printed` is the string as typeset; it must equal value rounded to its own decimals, in both files."""
        if "e" in printed:
            m = printed.split("e")[0]
            decimals = len(m.split(".")[1]) if "." in m else 0
            self.assertEqual(f"{value:.{decimals}e}".replace("e+", "e").replace("e0", "e"), printed)
        else:
            decimals = len(printed.split(".")[1]) if "." in printed else 0
            self.assertEqual(f"{value:.{decimals}f}", printed)
        token = f"\\num{{{printed}}}" if wrap else f"${printed}$"
        for lang, text in TEX.items():
            self.assertIn(token, text, f"{token} missing from {lang}.tex")


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestInterpretability(Printed):
    def test_c1_shapley(self):
        r = S.interpretability_c1()
        self.assertEqual(r["v"], {"0": 0.0, "1": 6.0, "2": 0.0, "12": 8.0})
        self.assertAlmostEqual(r["phi"][0], 7.0)
        self.assertAlmostEqual(r["phi"][1], 1.0)
        self.assertAlmostEqual(r["sum"], 8.0)

    def test_c2_conformal(self):
        r = S.interpretability_c2()
        self.assertEqual(r["k19"], 18)
        self.assertEqual(r["q19"], 18.0)          # scores 1..19: the 18th smallest, i.e. the second largest
        self.assertEqual(r["k8"], 9)
        self.assertTrue(math.isinf(r["q8"]))
        self.assertEqual(r["min_n"], 9)
        self.num(9 * 0.9, "8.1")

    def test_c3_integrated_gradients(self):
        r = S.interpretability_c3()
        self.assertAlmostEqual(r["ig"], 9.0, places=5)
        self.assertEqual(r["completeness"], 9)
        self.assertEqual(r["grad_x_input"], 18)


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestFairness(Printed):
    def test_c1_rates_and_identity(self):
        r = S.fairness_ethics_c1()
        a, b = r["rates"][0], r["rates"][1]
        self.num(a["selection"], "0.5")
        self.num(a["tpr"], "0.72")
        self.num(a["fpr"], "0.133333")
        self.num(a["ppv"], "0.9")
        self.num(b["selection"], "0.3")
        self.num(b["tpr"], "0.45")
        self.num(b["fpr"], "0.15")
        self.num(b["ppv"], "0.75")
        self.assertAlmostEqual(r["identity"][0], a["fpr"])
        self.assertAlmostEqual(r["identity"][1], b["fpr"])
        self.num(50 / 80, "0.625")

    def test_c2_reweighing(self):
        r = S.fairness_ethics_c2()
        w = r["weights"]
        self.assertAlmostEqual(w[(0, 1)], 14 / 15)
        self.assertAlmostEqual(w[(0, 0)], 10 / 9)
        self.assertAlmostEqual(w[(1, 1)], 7 / 6)
        self.assertAlmostEqual(w[(1, 0)], 5 / 6)
        for k in (0, 1):
            self.num(r["base"][k], "0.583333")
            self.assertAlmostEqual(r["base"][k], 7 / 12)

    def test_c3_emissions(self):
        r = S.fairness_ethics_c3()
        self.num(r["it"], "230.4")
        self.num(r["energy"], "253.44")
        self.num(r["co2"], "12.672")
        self.num(r["co2_old"], "182.016")
        self.num(r["ratio"], "14.36")
        self.num(r["pue_ratio"], "1.44")


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestAiSecurity(Printed):
    def test_c1_tree(self):
        r = S.ai_security_c1()
        self.num(r["branch1"], "0.09")
        self.num(r["branch2"], "0.092")
        self.num(r["old_root"], "0.2436")
        self.num(r["survive"], "0.809754")
        self.num(r["root"], "0.1902")
        h = r["halved"]
        self.num(h[(2, 1)], "0.1492")
        for leaf in ((1, 1), (1, 2), (1, 3)):
            self.num(h[leaf], "0.1502")
        self.num(h[(2, 2, 1)], "0.1581")
        self.num(h[(3,)], "0.1820")
        self.num(h[(2, 2, 2)], "0.1849")
        self.assertEqual(min(h, key=h.get), (2, 1))
        self.assertGreater((r["old_root"] - r["root"]) / r["old_root"], 0.2)

    def test_c2_rule_of_three(self):
        r = S.ai_security_c2()
        self.num(r["exact"], "0.0247")
        self.num(r["three"], "0.025")
        self.num(r["raw"], "597.6")
        self.assertEqual(r["need"], 598)
        self.assertEqual(r["more"], 478)
        self.assertLess(r["bound_need"], 0.005)
        self.assertGreaterEqual(r["bound_before"], 0.005)
        self.assertAlmostEqual(r["three_need"], 600)

    def test_c3_layers(self):
        r = S.ai_security_c3()
        self.num(r["miss_all"], "0.006")
        self.num(r["pass_all"], "0.941192")
        self.num(r["blocked"], "0.0588")
        self.num(100 * r["blocked"], "5.88")


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestPrivacy(Printed):
    def test_c1_laplace(self):
        r = S.privacy_c1()
        self.num(r["sens"], "0.0002")
        self.num(r["b"], "0.001")
        self.num(r["sd"], "0.0014")
        self.num(r["half95"], "0.0030")
        self.num(100 * r["half95"], "0.30")
        self.assertAlmostEqual(r["count_scale"], 5)

    def test_c2_budget(self):
        r = S.privacy_c2()
        self.assertEqual(r["queries"], 144)
        self.num(r["each"], "0.0208")
        self.assertAlmostEqual(r["scale"], 48)
        self.num(r["half95"], "143.8")
        self.num(r["scale_one"], "0.333")
        self.assertAlmostEqual(r["scale_parallel"], 4)

    def test_c3_attacker(self):
        r = S.privacy_c3()
        self.num(r[1.0]["exp"], "0.606531")
        self.num(r[1.0]["acc"], "0.6967")
        self.num(r[1.0]["bound"], "0.7311")
        self.num(r[0.1]["exp"], "0.951229")
        self.num(r[0.1]["acc"], "0.5244")
        self.num(r[0.1]["bound"], "0.5250")


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestGovernance(Printed):
    def test_c1_compute(self):
        r = S.governance_c1()
        self.num(r["flops"], "1.44e25")
        self.assertTrue(r["over"])
        self.num(r["tokens_at"], "1.39e13")

    def test_c2_audit(self):
        r = S.governance_c2()
        self.assertEqual(r["n0"], 99)
        self.assertEqual(r["n1"], 157)
        self.num(r["raw0"], "98.35")
        self.num(r["upper0"], "0.0298")
        self.num(r["upper1"], "0.02986")
        self.num(r["upper1_before"], "0.03005")
        self.num(r["ratio"], "1.6")

    def test_c3_fines(self):
        r = S.governance_c3()
        self.assertAlmostEqual(r["large"], 18e6)
        self.assertAlmostEqual(r["sme"], 0.6e6)
        self.num(r["sme"] / 1e6, "0.6")
        self.assertAlmostEqual(r["breakeven"], 500e6)


# ================================================================ [N] exercises
# Chapter numbers quoted in the [N] solutions must still be in the chapters (cache: these .tex files are tracked).
CHAPTERS = {c: (ROOT / f"book/parts/trustworthy-ai/{c}/vi.tex").read_text(encoding="utf-8")
            for c in ("interpretability", "fairness-ethics", "ai-security", "privacy", "governance")}

if S is not None:
    from aiguide.memo import memo_module
    SM = memo_module(S)                      # the selective-labels simulation is cached on disk


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestAdvancedTrustworthy(Printed):
    def quoted(self, chapter, token):
        """A chapter fact the solution relies on is still stated in the chapter."""
        self.assertIn(token, CHAPTERS[chapter], f"{token} no longer in chapter {chapter}")

    def test_interpretability_n1_linear_shap(self):
        r = S.interpretability_n1()
        self.assertLess(r["max_diff"], 1e-12)
        self.assertAlmostEqual(r["weight_sum"], 1.0)
        for d in (2, 3, 5):
            self.assertLess(S.interpretability_n1(d=d, seed=d)["max_diff"], 1e-12)

    def test_interpretability_n2_conformal(self):
        r = S.interpretability_n2()
        self.assertEqual(r["k"], 8)
        self.num(r["exact"], "0.8")
        self.num(r["mc"], "0.8001")
        self.assertTrue(r["chapter_q_matches"])
        self.num(200000, "200000")
        for n in range(1, 60):                    # proved bounds: 1 - alpha <= coverage < 1 - alpha + 1/(n+1) when k <= n
            for alpha in (0.05, 0.1, 0.2, 0.33):
                c = S.conformal_coverage_exact(n, alpha)
                self.assertGreaterEqual(c, 1 - alpha - 1e-12)
                if math.ceil((n + 1) * (1 - alpha)) <= n:
                    self.assertLess(c, 1 - alpha + 1 / (n + 1))

    def test_interpretability_n3_completeness(self):
        r = S.interpretability_n3()
        self.num(r["sum_ig"], "-3.0343")
        self.num(r["delta"], "-3.0343")
        self.num(2000, "2000")

    def test_fairness_n1_identity(self):
        r = S.fairness_ethics_n1()
        self.assertLess(r["max_error"], 1e-13)
        self.assertEqual(r["fpr_at_ppv_one"], 0.0)
        self.num(1000, "1000")

    def test_fairness_n2_reweigh(self):
        r = S.fairness_ethics_n2()
        self.assertLess(r["max_error"], 1e-14)
        self.num(r["total_weight"], "5000")

    def test_fairness_n3_selective_labels(self):
        r = SM.fairness_ethics_n3()
        for key, printed in (("threshold", ("0.152", "0.126", "0.116", "0.115", "0.112")),
                             ("explore", ("0.152", "0.135", "0.128", "0.126", "0.127"))):
            for v, p in zip(r[key]["rate_b"], printed):
                self.num(v, p)
        a = r["threshold"]["rate_a"]
        self.num(min(a), "0.394")
        self.num(max(a), "0.408")
        self.num(r["threshold"]["labelled_b"][-1], "1528")
        self.num(r["explore"]["labelled_b"][-1], "2190")
        self.assertAlmostEqual(r["explore"]["labelled_b"][-1] / r["threshold"]["labelled_b"][-1], 1.43, delta=0.005)
        self.num(r["threshold_noflip"]["rate_b"][0], "0.210")
        self.num(r["threshold_noflip"]["rate_b"][-1], "0.203")
        self.num(r["explore"]["batch_profit"][-1], "0.136")
        self.num(r["threshold"]["batch_profit"][-1], "0.189")
        self.num(r["explore"]["test_profit"][-1], "0.193")
        self.num(r["threshold"]["test_profit"][-1], "0.190")
        self.num(S.recorded_logit_gap(0.5), "0.302")
        self.num(S.recorded_logit_gap(0.9), "1.017")
        self.num(10000, "10000")
        self.num(40000, "40000")

    def test_ai_security_n1_norms(self):
        r = S.ai_security_n1()
        self.assertAlmostEqual(r["linf_max"], r["eps_l1"], places=12)
        self.assertAlmostEqual(r["second_moment"], r["eps2_l2sq"], places=12)
        self.assertAlmostEqual(r["l2_value"], r["eps_l2"], places=12)
        self.assertLessEqual(r["l2_random_max"], r["eps_l2"] + 1e-12)
        self.assertEqual(r["ratio_1024"], 32)

    def test_ai_security_n2_label_only(self):
        r = S.ai_security_n2()
        self.assertTrue(r["scaled_same"])
        self.assertEqual(r["queries_per_point"], 20)
        self.assertEqual(6 * r["queries_per_point"], 120)
        self.assertEqual(r["queries"], 154)
        self.assertLess(r["angle_error"], 1e-6)
        self.quoted("ai-security", "Mô hình P01 có $6$ đặc trưng")

    def test_privacy_n1_attacker(self):
        r = S.privacy_n1()
        self.assertGreaterEqual(r["min_gap"], 0.0)
        self.assertLess(r["gap_formula_err"], 1e-12)
        self.assertAlmostEqual(r["best_t"], 0.5, places=4)
        self.assertAlmostEqual(r["best_acc"], r["closed_b2"], places=9)
        self.num(r["best_acc"], "0.6106")
        self.num(0.5, "0.5")

    def test_privacy_n2_zcdp(self):
        r = S.privacy_n2()
        self.num(r["L"], "13.82")
        self.num(r["L"] + 2, "15.82")
        self.num(r["rho"], "0.0676")
        self.num(r["sigma"], "60.82")
        self.assertAlmostEqual(r["eps_back"], 2.0, places=9)
        self.num(r["sigma_200_eps1"], "69.30")
        self.quoted("privacy", "\\num{69.30}")
        self.num(500 / 200, "2.5")

    def test_governance_n1_rule_of_three(self):
        r = S.governance_n1()
        for n, row in r["rows"].items():
            self.assertAlmostEqual(row["cp"], row["closed"], places=12)
            self.assertLess(row["closed"], row["three"])
            self.assertLessEqual(row["three"] - row["closed"], r["ln20"] ** 2 / (2 * n * n) + 1e-15)
        self.assertAlmostEqual(r["n_times_1e6"], r["ln20"], places=5)
        self.num(r["ln20"], "2.996")
        self.num(r["rows"][59]["closed"], "0.0495")
        self.num(3 / 59, "0.0508")

    def test_governance_n2_matrix(self):
        r = S.governance_n2()
        self.assertEqual(r["levels1"], (5, 3))
        self.assertEqual(r["levels2"], (2, 5))
        self.assertEqual((r["score1"], r["score2"]), (15, 10))
        self.assertEqual((r["loss1"], r["loss2"]), (50, 1000))
        self.assertEqual(r["loss2"] / r["loss1"], 20)
        self.assertTrue(r["same_cell"])
        self.assertAlmostEqual(r["same_ratio"], 1000)
        self.quoted("governance", "các ngưỡng xác suất mỗi năm $\\num{0.01}$, $\\num{0.05}$, $\\num{0.2}$, $\\num{0.5}$")


if __name__ == "__main__":
    unittest.main()
