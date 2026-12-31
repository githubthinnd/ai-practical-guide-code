"""Reproduce every number printed in the chapter "Capstone Project" (numpy, scipy and scikit-learn in code/.venv). The P01
generator's true churn probabilities give every expected profit exactly; risks, judge correction, sample sizes and costs
are closed-form or Monte Carlo on the stated assumptions; seeds are fixed."""
import math
import unittest

try:
    import numpy as np  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import capstone as C_raw
    from aiguide.memo import memo_module
    C = memo_module(C_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF = 0.00051


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestDataAndDecision(unittest.TestCase):
    def test_leakage_and_baselines(self):
        r = C.leakage_and_baselines()
        self.assertEqual((r["n_train"], r["n_test"]), (3500, 1500))
        self.assertAlmostEqual(r["base_rate"], 0.182, delta=HALF)
        self.assertAlmostEqual(r["singles"]["retention_offer"], 0.909, delta=HALF)
        self.assertAlmostEqual(max(v for k, v in r["singles"].items() if k != "retention_offer"), 0.609, delta=HALF)
        want = {"logreg": (0.690, 0.379), "gboost": (0.655, 0.327), "oracle": (0.693, 0.374), "leaky": (0.939, 0.862)}
        for k, (auc, ap) in want.items():
            self.assertAlmostEqual(r[k]["auc"], auc, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["ap"], ap, delta=HALF, msg=k)
        self.assertAlmostEqual(r["logreg"]["calib_gap"], -0.004, delta=HALF)

    def test_campaign_under_capacity(self):
        c = C.campaign_experiment()
        self.assertEqual(c["capacity"], 150)
        self.assertAlmostEqual(c["break_even"], 0.1389, delta=0.00005)
        want = {"rule": (20282, 125, 0.364), "model": (33220, 150, 0.446), "oracle": (33608, 150, 0.450)}
        for k, (profit, n, prec) in want.items():
            self.assertAlmostEqual(c[k]["profit"], profit, delta=0.51, msg=k)
            self.assertEqual(c[k]["contacted"], n, msg=k)
            self.assertAlmostEqual(c[k]["precision"], prec, delta=HALF, msg=k)
        self.assertAlmostEqual(c["uplift"], 12938, delta=0.51)
        self.assertAlmostEqual(c["uplift_ci"][0], 9387, delta=0.51)
        self.assertAlmostEqual(c["uplift_ci"][1], 16567, delta=0.51)
        self.assertAlmostEqual(100 / (0.3 * 2400), 0.1389, delta=0.00005)
        self.assertAlmostEqual(c["model"]["profit"] / c["oracle"]["profit"], 0.988, delta=HALF)
        self.assertEqual(c["capacity"] - c["rule"]["contacted"], 25)                # call slots the rule leaves unused
        self.assertEqual(round(0.3 * 2400), 720)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestRisksAndEvaluation(unittest.TestCase):
    def test_risk_register(self):
        t = C.risk_table()
        want = [("Trôi dữ liệu làm mô hình chọn sai khách hàng để gọi", 234.1, 64.2, 560.4),
                ("Lộ dữ liệu khách hàng qua prompt hoặc nhật ký", 202.9, 22.2, 686.1),
                ("Chênh lệch tỉ lệ được ưu đãi giữa các vùng", 181.3, 27.9, 539.3),
                ("Thư ưu đãi do LLM soạn hứa điều kiện sai", 119.5, 10.9, 414.8),
                ("Pipeline chấm điểm hằng đêm thất bại mà không ai biết", 54.9, 9.5, 159.3),
                ("Chi phí API LLM vượt ngân sách", 31.3, 6.8, 82.4)]
        for (name, mean, (lo, hi), _), (n2, m2, lo2, hi2) in zip(t, want):
            self.assertEqual(name, n2)
            self.assertAlmostEqual(mean, m2, delta=0.051, msg=name)
            self.assertAlmostEqual(lo, lo2, delta=0.051, msg=name)
            self.assertAlmostEqual(hi, hi2, delta=0.051, msg=name)

    def test_llm_and_online(self):
        r = C_raw.llm_and_online_plan()
        self.assertAlmostEqual(r["corrected"], 0.892, delta=HALF)
        self.assertAlmostEqual((0.88 + 0.70 - 1) / (0.95 + 0.70 - 1), 0.892, delta=HALF)
        self.assertAlmostEqual(0.88 + 0.70 - 1, 0.58, places=12)
        self.assertAlmostEqual(0.95 + 0.70 - 1, 0.65, places=12)
        self.assertEqual(r["items"], 411)
        self.assertEqual(round(1 / (1 - r["corrected"])), 9)                       # about one message in nine needs fixing
        self.assertEqual(r["per_arm"], 842)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestOperationsAndGovernance(unittest.TestCase):
    def test_covariate_drift(self):
        d = C.drift_experiment()
        self.assertAlmostEqual(d["psi_score"], 0.289, delta=HALF)
        self.assertAlmostEqual(d["psi_tenure"], 0.952, delta=HALF)
        self.assertAlmostEqual(d["true_rate_before"], 0.185, delta=HALF)
        self.assertAlmostEqual(d["true_rate_after"], 0.225, delta=HALF)
        self.assertAlmostEqual(d["mean_score_after"], 0.222, delta=HALF)
        self.assertAlmostEqual(d["profit_stale"], 102628, delta=0.51)
        self.assertAlmostEqual(d["profit_oracle"], 103077, delta=0.51)

    def test_concept_drift(self):
        d = C.concept_drift_experiment()
        self.assertEqual(d["psi_score"], 0.0)
        self.assertAlmostEqual(d["true_rate_after"], 0.235, delta=HALF)
        self.assertAlmostEqual(d["mean_score"], 0.181, delta=HALF)
        self.assertAlmostEqual(d["profit_stale"], 121507, delta=0.51)
        self.assertAlmostEqual(d["profit_oracle"], 126061, delta=0.51)
        self.assertAlmostEqual(d["profit_oracle"] - d["profit_stale"], 4554, delta=1)

    def test_audit(self):
        a = C_raw.audit_plan()
        self.assertEqual((a["n_2pct"], a["n_5pct"]), (149, 59))
        self.assertAlmostEqual(a["upper_2_in_300"], 0.0208, delta=0.00005)

    def test_tco(self):
        t = C.tco_table()
        want = {"retraining": 6.0, "scoring_service": 18.0, "llm_messages": 0.0648, "monitoring": 12.0,
                "human_review": 30.0, "governance": 20.0}
        self.assertEqual(set(t["items"]), set(want))
        for k, v in want.items():
            self.assertAlmostEqual(t["items"][k], v, places=9, msg=k)
        self.assertAlmostEqual(t["cost"], 86.0648, delta=1e-9)            # printed 86.06, the sum of the printed rows
        self.assertAlmostEqual(6.0 + 18.0 + 0.06 + 12.0 + 30.0 + 20.0, 86.06, places=9)
        self.assertAlmostEqual(t["value"], 6210, delta=0.51)
        self.assertAlmostEqual(t["ratio"], 72.2, delta=0.051)
        self.assertAlmostEqual(12 * 6000 * 1500 / 1e6, 108.0, places=9)            # million tokens a year

    def test_model_card(self):
        m = C.model_card()
        want = {"all": (1500, 0.690, 0.181, 0.182, 0.579), "central": (337, 0.656, 0.175, 0.175, 0.573),
                "highlands": (152, 0.687, 0.214, 0.197, 0.638), "north": (550, 0.701, 0.184, 0.202, 0.584),
                "south": (461, 0.702, 0.170, 0.158, 0.560)}
        for g, (n, auc, ms, rate, fl) in want.items():
            self.assertEqual(m[g]["n"], n, msg=g)
            self.assertAlmostEqual(m[g]["auc"], auc, delta=HALF, msg=g)
            self.assertAlmostEqual(m[g]["mean_score"], ms, delta=HALF, msg=g)
            self.assertAlmostEqual(m[g]["rate"], rate, delta=HALF, msg=g)
            self.assertAlmostEqual(m[g]["flagged"], fl, delta=HALF, msg=g)

    def test_card_uncertainty(self):
        m = C.model_card()
        h = m["highlands"]
        se = math.sqrt(h["rate"] * (1 - h["rate"]) / h["n"])
        self.assertLess(abs(h["mean_score"] - h["rate"]), se)                      # gap within the sampling uncertainty

    def test_rubric(self):
        self.assertEqual(sum(C_raw.RUBRIC.values()), 100)


if __name__ == "__main__":
    unittest.main()
