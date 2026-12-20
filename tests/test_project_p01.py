"""Reproduce every number of the P01 reference solution (Appendix F) and check that it is printed in both languages."""
import math
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

DEPENDS = ["book/appendices/project-solutions/p01/vi.tex", "book/appendices/project-solutions/p01/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p01/{lang}.tex").read_text(encoding="utf-8") for lang in ("vi", "en")}

try:
    import numpy as np
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import project_p01 as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def fmt(x, d=3):
    return f"\\num{{{x:.{d}f}}}"


class Printed(unittest.TestCase):
    def printed(self, *items):
        for s in items:
            for lang, text in TEX.items():
                self.assertIn(s, text, f"{lang}: {s}")

    def near(self, got, want, d=3, printed=True):
        self.assertEqual(f"{got:.{d}f}", f"{want:.{d}f}")
        if printed:
            self.printed(fmt(want, d))


@unittest.skipUnless(HAVE, "needs numpy, pandas and scikit-learn")
class TestMilestones01(Printed):
    def test_m0(self):
        r = P.m0_report()
        self.assertEqual(r["fingerprint"], "0e26dacf55261224")
        self.printed("0e26dacf55261224", "$232$", "\\num{4.64}\\%")
        self.assertEqual((r["n"], r["columns"], r["missing_login"], r["missing_any_other"]), (5000, 9, 232, 0))
        self.near(r["missing_login"] / r["n"] * 100, 4.64, 2, printed=False)
        self.near(r["churn"], 0.180)
        for got, want in ((r["by_missing"]["missing"], 0.216), (r["by_missing"]["present"], 0.178),
                          (r["by_plan"]["basic"], 0.225), (r["by_plan"]["standard"], 0.160), (r["by_plan"]["premium"], 0.083),
                          (r["by_tenure"][0], 0.235), (r["by_tenure"][1], 0.154), (r["by_tenure"][2], 0.067),
                          (r["by_region"]["highlands"], 0.210), (r["calls3"]["ge3"], 0.377), (r["calls3"]["lt3"], 0.162),
                          (r["offer"]["churn_if_offer"], 0.849), (r["offer"]["churn_if_none"], 0.032)):
            self.near(got, want)
        others = [r["by_region"][k] for k in ("north", "central", "south")]
        self.near(min(others), 0.167)
        self.near(max(others), 0.183)

    def test_m1(self):
        r = P.m1_baseline()
        self.near(r["log_loss"], 0.4364, 4)
        self.near(r["log_loss_base"], 0.4841, 4)
        self.assertEqual(r["repeat_max_diff"], 0.0)
        self.assertEqual(len(r["coef"]), 9)
        want = [("plan", -0.561, 0.571), ("tenure_months", -0.478, 0.620), ("support_calls_90d", 0.471, 1.601),
                ("days_since_login", 0.208, 1.231), ("region=south", -0.115, None), ("region=highlands", 0.111, None),
                ("login_missing", 0.099, None), ("region=north", -0.069, None), ("monthly_spend", -0.037, None)]
        for (name, c, o), (wn, wc, wo) in zip(r["coef"], want):
            self.assertEqual(name, wn)
            self.near(c, wc)
            if wo is not None:
                self.near(o, wo)
        s = P_raw.m1_scratch_check()
        self.assertLess(s["max_diff"], 1e-4)
        self.assertEqual(f"{s['max_diff']:.1e}", "6.0e-07")
        self.printed("\\num{6.0e-7}", "$300$")

    def test_m2_nested(self):
        r = P.m2_nested()
        self.assertEqual(r["best_C"], 0.01)
        self.near(r["cv_best"], 0.363)
        self.near(r["nested"], 0.360)
        self.near(r["nested_sd"], 0.053)
        self.printed("C = \\num{0.01}")

    def test_m2_evaluate(self):
        r = P.m2_evaluate(C=0.01)
        s = P_raw.four_way()
        allidx = np.concatenate(list(s.values()))
        self.assertEqual(len(set(allidx.tolist())), 5000)          # four disjoint sets: the test set is never used to choose
        self.near(r["base_rate_test"], 0.186)
        self.near(r["ap"], 0.317)
        self.near(r["ap_ci"][0], 0.262)
        self.near(r["ap_ci"][1], 0.384)
        self.assertGreater(r["ap_ci"][0], r["base_rate_test"])
        self.near(r["auc"], 0.660)
        self.near(r["auc_ci"][0], 0.617)
        self.near(r["auc_ci"][1], 0.702)
        self.near(r["oracle_ap"], 0.315)
        self.near(r["oracle_auc"], 0.654)
        c = r["calibration"]
        for k, val, test, brier in (("raw", 0.029, 0.026, 0.1433), ("platt", 0.024, 0.029, 0.1450),
                                    ("isotonic", 0.017, 0.041, 0.1457)):
            self.near(c[k]["ece_val"], val)
            self.near(c[k]["ece"], test)
            self.near(c[k]["brier"], brier, 4)
        self.assertEqual(r["chosen_calibration"], "isotonic")
        self.assertGreater(c["isotonic"]["ece"], c["raw"]["ece"])     # higher than uncalibrated, within sampling noise
        self.assertLessEqual(c["isotonic"]["ece"], 0.05)              # criterion: chosen model's test ECE <= 0.05
        self.near(0.9 * r["oracle_ap"], 0.2835, 4)                     # criterion: test AP >= 0.9 x oracle AP
        self.assertGreaterEqual(r["ap"], 0.9 * r["oracle_ap"])
        self.printed("\\num{0.05}", "\\num{0.9}")
        self.near(r["oracle_ece"], 0.034)
        t = r["threshold"]
        self.near(t["chosen"], 0.124)
        self.near(t["break_even"], 0.139)
        self.assertEqual(t["test_contacted"], 713)
        self.printed("$713$")
        for k, v in (("val_profit", 51580), ("test_realized", 43900), ("test_expected", 44864),
                     ("everyone_expected", 30829), ("oracle_expected", 47233)):
            self.assertEqual(round(t[k]), v, k)
            self.printed(f"\\num{{{v}}}")
        rows = {"tenure0": (477, 0.233, 0.928, 0.249), "tenure1": (393, 0.153, 0.800, 0.178),
                "tenure2": (130, 0.115, 0.600, 0.290), "north": (371, 0.178, 0.894, 0.217),
                "central": (233, 0.185, 0.814, 0.205), "south": (303, 0.188, 0.895, 0.256),
                "highlands": (93, 0.215, 0.750, 0.211)}
        for k, (n, churn, rec, prec) in rows.items():
            g = r["slices"][k]
            self.assertEqual(g["n"], n)
            line = f"${n}$ & {fmt(churn)} & {fmt(rec)} & {fmt(prec)}"
            self.printed(line)
            for got, want in ((g["churn"], churn), (g["recall"], rec), (g["precision"], prec)):
                self.near(got, want, printed=False)

    def test_m3(self):
        r = P.m3_leak()
        self.near(r["singles"]["retention_offer"], 0.910)
        self.near(r["singles"]["tenure_months"], 0.620)
        self.near(r["offer_given_churn"] * 100, 85.2, 1, printed=False)
        self.near(r["offer_given_stay"] * 100, 3.3, 1, printed=False)
        self.printed("\\num{85.2}\\%", "\\num{3.3}\\%")
        self.near(r["auc_clean"], 0.700)
        self.assertLessEqual(abs(r["auc_clean"] - 0.70), 0.01)
        self.near(r["auc_leaky"], 0.943)
        f = P_raw.m3_fit_only_on_fit_data()
        self.assertEqual(f["median_fit"], f["median_train"])
        self.assertNotEqual(f["median_fit"], f["median_all"])
        np.testing.assert_allclose(f["mean_scale"], f["mean_train_imputed"])
        self.assertEqual((f["median_train"][0], f["median_all"][0]), (12.0, 13.0))

    @reference_numbers
    def test_m4(self):
        r = P.m4_compare()
        for k, fold, lo, hi, gap in (("logreg", 0.699, 0.681, 0.718, 0.002), ("forest", 0.673, 0.653, 0.692, 0.028),
                                     ("boosting", 0.673, 0.653, 0.692, 0.029), ("oracle", 0.701, 0.683, 0.720, None)):
            self.near(r[k]["fold"], fold)
            self.near(r[k]["ci"][0], lo)
            self.near(r[k]["ci"][1], hi)
            if gap is not None:
                self.near(r[k]["gap"], gap)
        d = r["logreg_minus_boosting"]
        self.near(d["mean"], 0.027)
        self.near(d["ci"][0], 0.018)
        self.near(d["ci"][1], 0.036)
        self.assertGreater(r["logreg_minus_forest"]["ci"][0], 0)
        imp = P.m4_importance()
        self.assertEqual(imp["rank_perm"], imp["rank_effect"])
        for k, v in (("tenure_months", 0.088), ("support_calls_90d", 0.075), ("plan", 0.065), ("days_since_login", 0.012),
                     ("region", 0.001)):
            self.near(imp["perm"][k], v)
        self.assertLess(abs(imp["perm"]["monthly_spend"]), 0.001)
        for k, v in (("tenure_months", 0.656), ("support_calls_90d", 0.407), ("plan", 0.367), ("days_since_login", 0.215),
                     ("region", 0.121)):
            self.near(imp["effect"][k], v)

    @reference_numbers
    def test_m5(self):
        r = P.m5_models_at_capacity()
        self.near(r["break_even"], 0.139)
        self.assertEqual(round(r["random"]), 2583)
        for k, v in (("rule", 16619), ("forest", 16119), ("boosting", 16621), ("logreg", 20094), ("oracle", 20402)):
            self.assertEqual(round(r[k]["profit"]), v, k)
            self.assertEqual(r[k]["contacted"], 75)
            self.printed(f"\\num{{{v}}}")
        self.near(r["rule"]["precision"], 0.447)
        self.near(r["logreg"]["precision"], 0.511)
        self.assertEqual(round(r["uplift"]), 3475)
        self.assertEqual([round(x) for x in r["uplift_ci"]], [1117, 5851])
        self.printed("\\num{2583}", "\\num{3475}", "\\num{1117}", "\\num{5851}")
        ratio = r["logreg"]["profit"] / r["rule"]["profit"]
        self.near(ratio, 1.209)
        self.assertGreater(ratio, 1.2)
        best_baseline = max(r["rule"]["profit"], r["random"])
        self.assertGreater(r["logreg"]["profit"], best_baseline)
        e = P_raw.m5_experiment_design(r["logreg"]["precision"])
        self.near(e["s_break_even"], 0.082)
        self.assertEqual((e["per_arm"], e["campaigns"]), (332, 5))
        self.printed("$332$", "$5$ ")
        # Control customers come from the same model list: splitting a 75-customer list in half doubles the campaigns.
        self.assertEqual(math.ceil(2 * e["per_arm"] / P_raw.CAPACITY), 9)
        self.printed("$9$ ")


if __name__ == "__main__":
    unittest.main()
