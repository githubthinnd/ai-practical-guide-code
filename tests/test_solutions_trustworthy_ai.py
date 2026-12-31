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



# ================================================================ [A] exercises
if S is not None:
    from aiguide import interpret as _interp
    from aiguide.refplatform import reference_numbers
    SM_interp = memo_module(_interp)
else:  # pragma: no cover
    reference_numbers = lambda f: f


@unittest.skipIf(S is None, "needs numpy, scipy and torch")
class TestApplicationTrustworthy(Printed):
    def quoted(self, chapter, token):
        self.assertIn(token, CHAPTERS[chapter], f"{token} no longer in chapter {chapter}")

    def ints(self, *values):
        for v in values:
            for lang, text in TEX.items():
                self.assertIn(f"${v}$", text, f"${v}$ missing from {lang}.tex")

    @reference_numbers
    def test_interpretability_a1_customer(self):
        from aiguide import interpret
        r = SM.interpretability_a1()
        self.num(r["p"], "0.085")
        self.num(r["base_p"], "0.080")
        self.num(r["break_even"], "0.139")
        self.num(100 * r["share_above"], "65.3")
        self.num(r["true_p"], "0.111")
        for t, s in ((18, "0.174"), (24, "0.037"), (27, "0.097"), (30, "0.085"), (33, "0.025")):
            self.num(r["curve"][t], s)
        self.assertEqual(r["boot_positive"], 4)
        self.num(min(r["boot_phi"]), "-0.659")
        self.num(max(r["boot_phi"]), "0.920")
        self.num(r["logistic_tenure"], "-0.343")
        c = SM_interp.customer_explanation()
        self.num(c["phi"][0], "0.199")
        self.num(c["phi"][1], "0.545")
        self.num(c["truth"][0], "-0.351")
        self.num(c["fx"] - c["base"], "0.058")
        self.quoted("interpretability", "\\num{+0.545}")

    @reference_numbers
    def test_interpretability_a2_ale(self):
        r = SM.interpretability_a2()
        self.num(r["pd1"], "0.852")
        self.num(r["ale1"], "0.948")
        self.num(r["pd2"], "0.125")
        self.num(r["ale2"], "0.074")
        self.num(r["pd1_rms"], "0.158")
        self.num(r["ale1_rms"], "0.100")
        self.num(r["ale_sum"], "1.022")
        self.num(100 * r["off_top"], "88.9")
        self.num(r["r2"], "0.875")
        self.assertEqual(r["pd_below_ale"], 5)

    @reference_numbers
    def test_interpretability_a3_cqr(self):
        r = SM.interpretability_a3()
        self.assertEqual(r["n_scores"], 896)
        self.num(100 * r["raw"]["coverage"], "75.3")
        self.num(100 * r["raw"]["coverage_slow"], "37.5")
        self.assertEqual(f"{r['fixed']['q']:.1e}", "3.1e-06")
        for lang, text in TEX.items():
            self.assertIn("\\num{3.1e-6}", text)
        self.assertEqual(r["fixed"]["q"], r["slow_lo"])
        self.num(100 * r["atom_share"], "5.8")
        for k in ("fixed", "rolling"):
            self.num(100 * r[k]["coverage"], "82.3")
            self.num(100 * r[k]["coverage_slow"], "92.9")
            self.num(100 * r[k]["coverage_rest"], "80.7")
        self.assertEqual(r["rolling"]["q_min"], r["rolling"]["q_max"])
        self.num(r["fixed"]["width"], "37.6")
        self.num(100 * r["cal_coverage"], "81.7")

    def test_fairness_a1_audit(self):
        r = S.fairness_ethics_a1()
        b = r["rows"]
        self.num(b[0.8]["recorded_ppv"] * 100, "74.5")
        self.num(r["ppv_a"], "0.915")
        self.num(b[0.8]["true_ppv"], "0.884")
        self.num(r["base_recorded_b"], "0.410")
        self.num(r["base_true_b"], "0.487")
        self.num(b[0.8]["rate"], "0.207")
        for t, rate, rec, prof in ((0.85, "0.157", "0.783", "0.094"), (0.9, "0.100", "0.804", "0.073"),
                                   (0.95, "0.045", "0.825", "0.038")):
            self.num(b[t]["rate"], rate)
            self.num(b[t]["expected_recorded"], rec)
            self.num(b[t]["profit_b"], prof)
            self.assertLess(b[t]["expected_recorded"], 0.85)
        self.num(b[0.8]["profit_b"], "0.101")
        self.num(b[0.85]["true_ppv"], "0.910")
        self.assertAlmostEqual(1 - b[0.85]["rate"] / b[0.8]["rate"], 0.25, delta=0.02)

    @reference_numbers
    def test_fairness_a2_equalized_odds(self):
        r = SM.fairness_ethics_a2()
        tl, rec, op = r["true"], r["recorded"], r["opportunity"]
        self.num(tl["profit"], "0.1734")
        self.num(rec["profit"], "0.1414")
        self.num(op["profit"], "0.1881")
        self.num(tl["true"][0]["tpr"], "0.459")
        self.num(tl["true"][1]["tpr"], "0.448")
        self.num(tl["fpr_true"][0], "0.074")
        self.num(tl["fpr_true"][1], "0.068")
        self.num(100 * tl["rules"][0][0], "12.9")
        self.num(rec["true"][0]["tpr"], "0.474")
        self.num(rec["true"][1]["tpr"], "0.454")
        self.num(rec["fpr_true"][0], "0.109")
        self.num(rec["fpr_true"][1], "0.070")
        self.num(op["true"][0]["tpr"], "0.463")
        self.num(op["true"][1]["tpr"], "0.452")
        self.num(op["fpr_true"][0], "0.060")
        self.num(op["fpr_true"][1], "0.069")
        self.assertLess(tl["profit"], op["profit"])

    @reference_numbers
    def test_fairness_a3_flip(self):
        r = SM.fairness_ethics_a3()
        self.assertEqual(r["closest_flip"], 0.15)
        self.num(r["optimal_rate_b"], "0.207")
        self.num(r["optimal_tpr_b"], "0.376")
        rows = r["rows"]
        table = {"unaware": ("0.210", "0.185", "0.167", "0.152", "0.133", "0.118", "0.106"),
                 "reweighed": ("0.256", "0.236", "0.222", "0.212", "0.200", "0.192", "0.181")}
        tprs = {"unaware": ("0.381", "0.340", "0.311", "0.284", "0.251", "0.225", "0.202"),
                "reweighed": ("0.452", "0.421", "0.399", "0.382", "0.364", "0.350", "0.334")}
        for i, fl in enumerate(sorted(rows)):
            for m in table:
                self.num(rows[fl][m]["rate_b"], table[m][i])
                self.num(rows[fl][m]["tpr_b"], tprs[m][i])
            self.num(rows[fl]["true_label"]["rate_b"], "0.210")
        self.num(rows[0.0]["w_b1"], "1.249")
        self.num(rows[0.3]["w_b1"], "1.703")
        self.num(rows[0.0]["reweighed"]["rate_a"], "0.398")
        self.num(rows[0.0]["true_label"]["rate_a"], "0.423")
        for v in ("0.05", "0.25", "0.3"):
            self.num(float(v), v)

    @reference_numbers
    def test_ai_security_a1_adversarial_training(self):
        r = SM.ai_security_a1()
        s, a = r["standard"], r["adversarial"]
        for e, sf, sp, af, ap in ((0.01, "0.979", "0.970", "1.000", "1.000"), (0.02, "0.672", "0.281", "0.991", "0.984"),
                                  (0.04, "0.079", "0.001", "0.853", "0.530")):
            self.num(s[e]["fgsm"], sf)
            self.num(s[e]["pgd"], sp)
            self.num(a[e]["fgsm"], af)
            self.num(a[e]["pgd"], ap)
        self.assertEqual(a[0.0]["fgsm"], 1.0)
        self.quoted("ai-security", "\\num{0.281}")

    @reference_numbers
    def test_ai_security_a2_backdoor_cam(self):
        r = SM.ai_security_a2()
        p, c = r["poisoned"], r["clean"]
        self.num(p["attack"], "0.944")
        self.assertEqual(p["corner_good"], 1.0)
        self.num(100 * p["corner_defect"], "2.0")
        self.num(100 * p["corner_clean_defect"], "1.2")
        self.num(100 * p["on_defect_clean"], "76.4")
        self.num(100 * c["corner_defect"], "52.8")
        self.assertEqual(c["attack"], 0.0)
        self.assertEqual(p["positions"], 100)
        self.assertEqual(p["best_pos"], (1, 1))
        self.num(p["best_flip"], "0.944")
        self.num(p["second_flip"], "0.018")
        self.assertEqual(c["best_flip"], 0.0)
        self.assertEqual(round(c["corner_defect"] * 496), c["corner_defect"] * 496)
        self.ints(496, 100)

    @reference_numbers
    def test_ai_security_a3_rate_limit(self):
        r = SM.ai_security_a3()
        self.num(r["median"][150], "0.884")
        self.num(r["median"][200], "0.920")
        self.num(r["median"][300], "0.957")
        self.assertEqual(r["need"], 300)
        self.assertEqual(r["daily"], 2000)
        self.num(r["hours"], "3.6")
        self.num(24 * 200 / 2000, "2.4")
        self.assertEqual(r["one_key_days"], 3)
        self.num(2000, "2000")
        self.quoted("ai-security", "200: \\num{0.944}")

    def test_privacy_a1_ldiversity(self):
        r = S.privacy_a1()
        self.assertEqual(r["pareto"], [(72, 1300)])
        g = r["grid"]
        self.assertEqual(g[(72, 1300)]["classes"], 12)
        self.assertEqual(g[(72, 1300)]["k"], 76)
        self.assertEqual(g[(72, 700)]["k"], 1)
        self.num(100 * g[(72, 700)]["bad_share"], "0.12")
        self.assertEqual(g[(36, 1300)]["k"], 11)
        self.num(100 * g[(36, 1300)]["bad_share"], "0.64")
        self.num(r["auc"][(72, 1300)], "0.677")
        self.num(r["auc_full"], "0.690")
        self.ints(76, 12, "k = 11")

    def test_privacy_a2_dp_membership(self):
        r = S.privacy_a2()
        self.num(r[1.0]["sigma"], "69.30")
        self.num(r[8.0]["sigma"], "9.76")
        for eps, att, acc in ((1.0, "0.490", "0.649"), (8.0, "0.489", "0.714"), (math.inf, "0.488", "0.716")):
            self.num(r[eps]["attack_auc"], att)
            self.num(r[eps]["test_auc"], acc)
            self.assertLess(r[eps]["attack_max"], r[eps]["bound"])
        self.num(r[1.0]["bound"], "0.731")
        self.num(r[8.0]["bound"], "0.9997")
        self.num(max(r[e]["attack_max"] for e in r), "0.504")
        self.num(r[math.inf]["test_auc"] - r[1.0]["test_auc"], "0.067")
        self.assertAlmostEqual(S.dp_auc_bound(1.0, 0.0), math.e / (1 + math.e), places=8)

    def test_privacy_a3_scaling_leak(self):
        r = S.privacy_a3()
        self.assertEqual(r["n"], 3500)
        self.num(r["mean"], "214.95")
        self.num(r["sd"], "106.55")
        self.assertLess(r["err_mean"], 1e-10)
        self.assertLess(r["err_sd"], 1e-10)
        self.assertLess(r["max_spend"], 1300)
        self.num(r["dp_scale"], "13000")
        self.num(r["dp_attack_sd"], "18385")
        self.num(r["dp_mean_sd"], "5.25")
        self.num(3500, "3500")
        self.num(1300, "1300")

    def test_governance_a1_deadlines(self):
        r = S.governance_a1()
        self.assertEqual(r, {"finance": "01/09/2027", "other": "01/03/2027"})
        for lang, text in TEX.items():
            for vi, en in (("01/09/2027", "1 September 2027"), ("01/03/2027", "1 March 2027")):
                self.assertIn(vi if lang == "vi" else en, text)

    def test_governance_a2_register(self):
        r = S.governance_a2()
        names = r["names"]
        gap, inj, drift, back, api = names[4], names[2], names[0], names[3], names[5]
        self.assertTrue(gap.startswith("Chênh lệch") and api.startswith("Vượt chi phí"))
        lg, un = r["log"], r["uniform"]
        for d, (a, b, c, e) in ((lg, ("70.0", "23.8", "5.3", "0.9")), (un, ("72.6", "23.1", "3.9", "0.4"))):
            self.num(100 * d["top"][gap], a)
            self.num(100 * d["top"][inj], b)
            self.num(100 * d["top"][drift], c)
            self.num(100 * d["top"][back], e)
        self.assertEqual(sum(v == 0 for v in lg["top"].values()), 4)
        self.assertEqual(lg["rank_range"][gap], (1, 3))
        self.assertEqual(lg["rank_range"][api], (6, 8))
        self.assertEqual(lg["rank_range"][back], (2, 5))
        self.num(100 * lg["keep"][api], "74.4")
        middle = [lg["keep"][n] for n in names if n not in (gap, api)]
        self.num(100 * min(middle), "44")
        self.num(100 * max(middle), "51")
        self.num(450 / 300, "1.5")

    def test_governance_a3_model_card(self):
        r = S.governance_a3()
        self.num(r["auc"], "0.6900")
        self.num(r["sd"], "0.019")
        self.num(r["z"], "1.06")
        self.num(0.02, "0.02")


if __name__ == "__main__":
    unittest.main()
