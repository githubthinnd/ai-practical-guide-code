"""Appendix E, part "Enterprise AI in Practice": every number printed in the worked answers is recomputed (with the
chapters' own functions where the exercise names them) and must appear in both language versions."""
import math
import pathlib
import unittest

DEPENDS = ["book/appendices/solutions/enterprise/vi.tex", "book/appendices/solutions/enterprise/en.tex"]
ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import solutions_enterprise as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


class Printed(unittest.TestCase):
    def shown(self, text):
        for t, path in zip(TEXTS, DEPENDS):
            self.assertIn(text, t, msg=f"{text!r} missing from {path}")

    def num(self, value, printed):
        """value rounds to the printed decimal string, and \\num{printed} appears in both files."""
        places = len(printed.split(".")[1]) if "." in printed and "e" not in printed else 0
        tol = 0.5 * 10 ** -places if "e" not in printed else 0.05 * abs(float(printed))
        self.assertAlmostEqual(value, float(printed), delta=tol + 1e-12, msg=printed)
        self.shown(f"\\num{{{printed}}}")


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestEnterprise(Printed):
    def test_recommender(self):
        r = S.recommender_c1()
        self.assertAlmostEqual(r["true"], 3)
        for v, p in zip(r["weights"], ("0.001", "0.004", "0.016", "0.016", "0.016")):
            self.num(v, p)
        self.num(r["num"], "0.201")
        self.num(r["den"], "0.053")
        self.num(r["observed"], "3.792")
        self.assertAlmostEqual(r["ips"], 3)
        self.assertEqual(r["counts"], [1000, 4000, 16000, 16000, 16000])
        for p in ("1000", "4000", "16000"):
            self.shown(f"\\num{{{p}}}")
        self.num(r["observed"] - 3, "0.79")
        self.num(1.29 / 0.31 - 3, "1.16")
        r = S.recommender_c2()
        self.assertEqual(r["left_ms"], 70)
        self.num(r["k"], "2333")
        self.num(r["share"], "0.0004666")
        self.num(100 * r["share"], "0.047")
        self.num(r["k_equiv"], "0.23")
        self.assertAlmostEqual(r["smallest_share"], 0.02)
        self.assertAlmostEqual(r["k_for_100"], 1e6)
        self.assertAlmostEqual(r["k_for_100"] * 30e-6, 30)
        r = S.recommender_c3()
        self.num(r["ips"], "3.143")
        self.num(r["snips"], "0.524")
        self.assertEqual((r["num"], r["den"], r["n"]), (22, 42, 7))

    def test_document_ai(self):
        r = S.document_ai_c1()
        self.assertEqual(r["fields"], 38)
        self.num(r["all"], "0.6826")
        self.num(100 * r["all"], "68.3")
        self.num(r["header"], "0.9415")
        self.num(100 * r["header"], "94.1")
        r = S.document_ai_c2()
        self.num(r["p_star"], "0.0909")
        self.assertEqual((r["below"], r["above"]), (3, 1))
        self.assertAlmostEqual(r["costs_at_0.1"][1], 0.9)
        self.assertAlmostEqual(r["costs_at_0.1"][3], 1.0)
        r = S.document_ai_c3()
        self.assertAlmostEqual(r["uniform"], 1e-5)
        self.assertAlmostEqual(r["per_million"], 10)
        self.num(r["uniform_same"], "0.0111")
        self.num(r["same_given_both"], "0.0333")
        self.num(r["lookalike"], "3e-5")
        self.assertAlmostEqual(r["lookalike_per_million"], 30)
        self.assertAlmostEqual(r["factor"], 3)

    def test_vision_industry(self):
        r = S.vision_industry_c1()
        for p, (ppv, esc, rej) in {0.001: ("0.045", 50, "19980"), 0.01: ("0.324", 500, "19800"),
                                   0.05: ("0.714", "2500", "19000")}.items():
            self.num(r[p]["ppv"], ppv)
            self.assertAlmostEqual(r[p]["escape"], float(esc))
            self.num(r[p]["reject"], rej)
        self.num(0.001 * 0.95, "0.00095")
        self.num(0.999 * 0.02, "0.01998")
        self.num(0.01 * 0.95, "0.0095")
        self.num(0.99 * 0.02, "0.0198")
        self.num(0.05 * 0.95, "0.0475")
        self.num(0.95 * 0.02, "0.019")
        self.assertEqual(round(1 / r[0.001]["ppv"]), 22)
        r = S.vision_industry_c2()
        self.assertEqual((r["rows"], r["cols"], r["tiles"]), (11, 13, 143))
        self.num(r["total_ms"], "457.5")
        self.num(r["per_min"], "131.1")
        self.assertEqual(r["per_min_floor"], 131)
        self.assertEqual(round(100 * 100 / r["total_ms"]), 22)
        self.num(60000 / (r["total_ms"] - 100), "167.8")
        r = S.vision_industry_c3()
        self.num(r["delta"], "0.05")
        self.num(r["pixels"], "6000")
        self.num(r["exposure_us"], "20.8")
        self.num(r["exposure_s"], "2.08e-5")
        self.assertAlmostEqual(r["blur_check"], 0.5)

    def test_ai_strategy(self):
        r = S.ai_strategy_c1()
        self.assertAlmostEqual(r["base"], 3)
        self.num(r["ratio"], "1.6")
        self.num(r["go"], "0.7")
        self.num(r["gated"], "3.5")
        self.num(r["gain"], "0.5")
        self.num(r["spend"], "4.5")
        self.num(r["ratio_gated"], "1.78")
        r = S.ai_strategy_c2()
        self.assertAlmostEqual(r["monthly"], 780)
        self.assertEqual(r["cum"], [-1800, -1020, -240, 540])
        self.assertEqual(r["payback"], 3)
        self.num(r["rate_m"], "0.00949")
        self.num(r["annuity"], "30.375")
        self.num(r["npv"], "21892")
        self.assertAlmostEqual(-1800 + 780 * r["annuity"], r["npv"], places=6)
        self.assertEqual(round(r["npv"] - 18003, -2), 3900)
        r = S.ai_strategy_c3()
        self.assertEqual((r["did"], r["before_after"], r["trend"]), (-1, -2, -1))

    def test_capstone(self):
        r = S.capstone_c1()
        self.num(r["be"], "0.25")
        self.assertEqual((r["capacity"], r["old_contacted"], r["new_contacted"], r["above_be"]), (150, 150, 150, 348))
        self.num(r["q_at_capacity"], "0.337")
        self.num(r["profit_new"], "17683")
        self.shown("\\num{33220}")
        r = S.capstone_c2()
        self.num(r["corrected"], "0.918")
        self.num(r["old_corrected"], "0.892")
        self.num(r["num"], "0.78")
        self.num(r["den"], "0.85")
        self.assertEqual((r["items"], r["old_items"]), (323, 411))
        r = S.capstone_c3()
        self.assertEqual(r["n"], 299)
        self.num(r["exact"], "298.07")
        self.assertLess(r["upper_n"], 0.01)
        self.assertGreaterEqual(r["upper_prev"], 0.01)
        self.assertAlmostEqual(r["rule"], 300)
        self.num(r["minus_ln"], "2.996")
        from aiguide.governance import audit_n
        self.assertEqual(audit_n(0.01, errors=1), 473)
        self.assertAlmostEqual(math.log(0.05) / math.log(0.99), r["exact"])


# ================================================================ [A] exercises
if HAVE:
    from aiguide.memo import memo_module
    from aiguide.refplatform import reference_numbers
    SM = memo_module(S)                      # experiments that train models are cached on disk, see aiguide/memo.py
else:  # pragma: no cover
    def reference_numbers(f):
        return f


def pct(x):
    return 100 * x


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestEnterpriseA(Printed):
    def test_recommender_a1(self):
        self.shown("$20\\%$")

    @reference_numbers
    def test_recommender_a2(self):
        r = S.recommender_a2()
        self.num(r["e_min"], "0.040")
        self.num(r["e_max"], "6.25")
        self.num(pct(r["density"]), "4.47")
        self.assertEqual(r["n_obs_min"], 7)
        self.num(r["n_obs_median"], "115.5")
        self.assertLess(r["ips_gap"], 1e-12)
        self.num(r["spearman_naive"], "0.983")
        self.num(r["spearman_ips"], "0.962")
        self.num(r["base_naive"], "0.994")
        self.num(r["base_ips"], "0.989")
        self.num(r["base_mae_ips"], "0.083")
        self.num(r["mae_ips"], "0.127")
        self.num(r["spearman_likes"], "0.671")
        self.num(r["spearman_likes_e"], "0.610")
        self.num(r["spearman_naive"], "0.98")
        self.num(r["spearman_ips"], "0.96")

    @reference_numbers
    def test_recommender_a3(self):
        r = SM.recommender_a3()
        ts, eps = r["ts"], r["eps"]
        self.num(ts["utility"], "0.166")
        self.num(eps["utility"], "0.163")
        self.num(ts["gini"], "0.929")
        self.num(eps["gini"], "0.911")
        self.assertEqual((ts["top10_discovered"], eps["top10_discovered"]), (1.0, 1.0))
        self.num(ts["utility_last"], "0.172")
        self.num(eps["utility_last"], "0.168")
        self.num(r["oracle"], "0.173")
        self.num(r["ts_informed"]["utility"], "0.168")
        self.num(r["ts_informed"]["gini"], "0.942")
        self.assertGreater(ts["utility"], eps["utility"])

    def test_document_ai_a1(self):
        r = S.document_ai_a1()
        self.num(r["doc"], "0.737")
        self.num(pct(r["recall"]), "83.3")
        self.num(pct(r["f1"]), "90.9")
        self.assertEqual(r["precision"], 1.0)
        self.num(r["n"], "1118")
        for t in ("99.6", "19.6", "41.7"):
            self.shown(f"\\num{{{t}}}")

    def test_document_ai_a2(self):
        r = SM.document_ai_a2(shuffle=True)
        self.assertEqual((r["seen"]["exact"]["f1"], r["seen"]["exact"]["wrong"]), (1.0, 0))
        self.num(pct(r["unseen"]["exact"]["f1"]), "90.9")
        self.assertEqual(r["unseen"]["exact"]["wrong"], 0)
        self.num(pct(r["seen"]["fuzzy"]["f1"]), "83.1")
        self.num(pct(r["unseen"]["fuzzy"]["f1"]), "83.4")
        self.assertEqual((r["seen"]["fuzzy"]["wrong"], r["unseen"]["fuzzy"]["wrong"]), (152, 149))
        for g in ("seen", "unseen"):
            self.assertEqual((r[g]["fuzzy_neg"]["f1"], r[g]["fuzzy_neg"]["wrong"]), (1.0, 0))
        self.num(r["sims"]["Tổng tiền thanh toán"], "0.5")
        self.num(r["sims"]["Cộng tiền hàng"], "0.467")
        self.num(r["sims"]["sub_vs_total"], "0.588")
        self.num(0.45, "0.45")
        u = SM.document_ai_a2(shuffle=False)
        self.assertEqual((u["seen"]["fuzzy"]["wrong"], u["unseen"]["fuzzy"]["wrong"]), (1, 3))

    def test_document_ai_a3(self):
        r = SM.document_ai_a3()
        for k in ("digit", "transpose", "separator"):
            self.assertEqual(r[k]["detected"], 1.0)
        self.assertEqual(r["times"]["missed"], 1)
        self.assertEqual(r["all_times"], 0.0)
        self.assertAlmostEqual(r["all_divide"], 0.45)
        self.shown("$45\\%$")
        self.shown("\\num{200000}")

    @reference_numbers
    def test_vision_a1(self):
        r = SM.vision_a1()
        f = r["fixed"]
        self.num(pct(f[1.0]["fpr"]), "0.92")
        self.num(pct(f[1.2]["fpr"]), "15.1")
        self.num(pct(f[1.4]["fpr"]), "24.5")
        self.assertEqual(f[0.8]["fpr"], 0.0)
        self.num(pct(f[0.8]["recall"]), "5.5")
        pi = [r["per_image"][g]["fpr"] for g in r["per_image"]]
        self.num(pct(min(pi)), "0.92")
        self.num(pct(max(pi)), "1.02")
        self.num(pct(max(r["augmented"][g]["fpr"] for g in r["augmented"])), "2.25")

    def test_vision_a2(self):
        r = SM.vision_a2()
        for k, (kn, st) in {1: ("0.973", "0.535"), 2: ("0.870", "0.561"), 4: ("0.586", "0.723"),
                            "max": ("0.960", "0.658")}.items():
            self.num(r[k]["known"], kn)
            self.num(r[k]["stain"], st)
        self.num(r["max"]["stain"], "0.66")
        self.num(r["max"]["known"], "0.96")

    @reference_numbers
    def test_vision_a3(self):
        r = SM.vision_a3()
        for p, (F, R, cost, none) in {0.001: ("0.41", "74.6", "16.8", "50"), "chapter": ("2.25", "87.8", "53.0", "250"),
                                      0.02: ("5.01", "91.5", "134.2", "1000")}.items():
            b = r[p]["best"]
            self.num(pct(b["fpr"]), F)
            self.num(pct(b["recall"]), R)
            self.num(b["cost_per_1000"], cost)
            self.assertAlmostEqual(r[p]["no_inspection_cost"], float(none))
        self.num(pct(r["p_fixed"]), "0.051")
        self.num(pct(r["p_fixed"]), "0.05")
        self.num(pct(r["recall_f0"]), "47.8")
        self.assertEqual(r["n_neg"], 978)
        self.num(-math.log(0.05), "2.996")
        self.num(pct(r["f_up"]), "0.306")
        self.num(pct(r["p_strict"]), "0.013")

    @reference_numbers
    def test_ai_strategy_a1(self):
        r = S.ai_strategy_a1()
        from aiguide.strategy import PROJECTS
        ev = sum(PROJECTS[i][2] * PROJECTS[i][3] - PROJECTS[i][1] for i in r["plans"]["diversified"])
        self.num(ev, "18.85")
        self.assertEqual(sum(PROJECTS[i][1] for i in r["plans"]["diversified"]), 13)
        table = {0.0: {"ratio": ("0.038", 3), "optimal": ("0.063", -1), "moonshot": ("0.424", -15), "diversified": ("0.042", 0)},
                 0.5: {"ratio": ("0.058", -2), "optimal": ("0.075", -3), "moonshot": ("0.424", -15), "diversified": ("0.042", 0)},
                 1.0: {"ratio": ("0.087", -9), "optimal": ("0.091", -7), "moonshot": ("0.425", -15), "diversified": ("0.042", 0)}}
        for rho, rows in table.items():
            for name, (pl, p5) in rows.items():
                self.num(r[rho][name]["p_loss"], pl)
                self.assertEqual(r[rho][name]["p5"], p5)
        self.shown("\\num{100000}")

    @reference_numbers
    def test_ai_strategy_a2(self):
        r = S.ai_strategy_a2()
        self.num(r["mean"], "-1.01")
        self.num(r["sd"], "0.19")
        self.num(r["two_sd"], "0.18")
        self.assertAlmostEqual(r["noise_free"], -1.0)
        self.assertEqual(r["cells"], 24)
        self.assertGreater(r["sd"], r["two_sd"])

    @reference_numbers
    def test_ai_strategy_a3(self):
        r = S.ai_strategy_a3()
        self.num(r["report_hours"], "1866.7")
        self.num(r["report_hours"], "1867")
        self.num(r["trend"], "1.8")
        self.num(-r["naive"], "-2.80")
        self.num(-r["effect"], "-1.01")
        self.assertAlmostEqual(r["effect"], 1.01, delta=0.005)
        self.num(r["sd"], "0.18")
        self.num(r["effect"], "1.008")
        self.num(1.008 * 40000 / 60, "672")
        self.num(r["hours"], "672")
        self.num(r["lo"], "0.66")
        self.num(r["hi"], "1.36")
        self.num(r["hours_lo"], "438")
        self.num(r["hours_hi"], "906")
        self.num(r["hours_half"], "336")
        self.num(1.96, "1.96")
        self.num(40000, "40000")

    def test_capstone_a1(self):
        r = S.capstone_a1()
        self.assertAlmostEqual(r["profit"], r["chapter_profit"])
        self.num(r["profit"], "33220")
        self.num(r["target"], "28237")
        self.num(r["s_new"], "0.269")
        self.num(pct(r["s_rel"]), "10.3")
        self.num(r["cd_score"], "0.181")
        self.num(r["cd_rate"], "0.235")
        self.num(r["cd_loss"], "4554")
        self.num(0.30, "0.30")

    def test_capstone_a2(self):
        r = S.capstone_a2()
        self.assertEqual((r["points"], r["total"]), ([15, 20, 25, 20, 20], 100))
        self.shown("$15$, $20$, $25$, $20$")

    @reference_numbers
    def test_capstone_a3(self):
        r = SM.capstone_a3()
        self.num(r["base_auc"], "0.693")
        self.assertAlmostEqual(r["base_profit"], r["oracle_profit"])
        self.num(r["oracle_profit"], "33608")
        self.num(r["a"], "0.246")
        self.num(r["lr1"], "8.2")
        self.num(r["auc"], "0.751")
        self.num(r["profit"], "49937")
        self.num(r["gain"], "16329")
        self.num(0.03, "0.03")
        self.num(0.75, "0.75")
        self.num(1500, "1500")


if __name__ == "__main__":
    unittest.main()
