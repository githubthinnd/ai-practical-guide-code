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


if __name__ == "__main__":
    unittest.main()
