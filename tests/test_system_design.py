"""Reproduce every number printed in the chapter "Designing AI System Architecture" (numpy; scikit-learn 1.7.2 for the
P01 experiments, in code/.venv). Prices, rates and service times are illustrative assumptions stated in the chapter."""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import system_design as S_raw
    from aiguide.memo import memo_module
    S = memo_module(S_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/ai-engineering/ml-system-design"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestRequirements(unittest.TestCase):
    def test_availability_worked_example(self):
        r = S.availability_example()
        self.assertAlmostEqual(r["one"], 0.992514, places=6)
        self.assertAlmostEqual(0.9995 * 0.999, 0.9985005, places=9)
        self.assertAlmostEqual(0.9985005 * 0.995, 0.993508, places=6)
        self.assertAlmostEqual(0.993508 * 0.999, 0.992514, places=6)
        self.assertAlmostEqual((1 - 0.992514) * 43200, 323.4, delta=0.051)
        self.assertAlmostEqual(r["down_one"], 323.4, delta=0.051)
        self.assertAlmostEqual(r["budget_995"], 216.0, places=6)
        self.assertAlmostEqual(r["two_llm"], 0.999975, places=9)
        self.assertAlmostEqual(r["two"], 0.997477, places=6)
        self.assertAlmostEqual((1 - 0.997477) * 43200, 109.0, delta=0.051)
        self.assertAlmostEqual(r["down_two"], 109.0, delta=0.051)
        self.assertAlmostEqual(100 * r["one"], 99.25, delta=0.0051)
        self.assertAlmostEqual(323.4 / 216, 1.5, delta=0.0051)               # "overruns the error budget 1.5 times"

    def test_correlated_fallback(self):
        a = S_raw.correlated_fallback()
        self.assertAlmostEqual(a, 0.99749, delta=0.000005)
        self.assertAlmostEqual(S.correlated_fallback_sim(), a, delta=0.0001)
        self.assertAlmostEqual(S.availability_example()["two_corr"], 0.995002, places=6)
        self.assertAlmostEqual((1 - 0.995002) * 43200, 215.9, delta=0.051)
        self.assertAlmostEqual(S_raw.correlated_fallback(common=0.0), 0.999975, places=9)
        self.assertAlmostEqual(S_raw.correlated_fallback(common=1.0), 0.995, places=9)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestFreshness(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(math.exp(-2 / 48), 0.959189, places=6)
        self.assertAlmostEqual(1 - math.exp(-0.5), 0.393469, places=6)
        self.assertAlmostEqual(0.393469 / 0.5, 0.786938, places=6)
        self.assertAlmostEqual(0.959189 * 0.786938, 0.7548, delta=0.00005)
        self.assertAlmostEqual(S_raw.in_time(24, 2, 48), 0.7548, delta=0.00005)

    def test_table(self):
        r = S.freshness_experiment()
        want = {"daily": (75.48, 75.43, 14.0, 500000), "hourly": (98.45, 98.47, 0.75, 12000000),
                "stream": (99.97, 99.96, 0.0167, 5000)}
        for k, (f, s, d, full) in want.items():
            self.assertAlmostEqual(100 * r[k]["formula"], f, delta=0.0051, msg=k)
            self.assertAlmostEqual(100 * r[k]["simulated"], s, delta=0.0051, msg=k)
            self.assertAlmostEqual(r[k]["mean_delay"], d, delta=0.0051, msg=k)
            self.assertEqual(r[k]["full"], full)
            self.assertEqual(r[k]["incremental"], 5000)
        self.assertAlmostEqual(r["hourly"]["formula"] - r["daily"]["formula"], 0.23, delta=0.0051)
        self.assertAlmostEqual(98.45 - 75.48, 22.97)
        self.assertAlmostEqual(99.97 - 98.45, 1.5, delta=0.051)
        self.assertAlmostEqual(r["daily"]["formula"], 0.755, delta=HALF)      # summary: 75.5% and 98.5%
        self.assertAlmostEqual(r["hourly"]["formula"], 0.985, delta=HALF)
        # mean delay is period / 2 + lag
        self.assertAlmostEqual(24 / 2 + 2, 14.0)
        self.assertAlmostEqual(1 / 2 + 0.25, 0.75)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestFeedback(unittest.TestCase):
    def test_one_period(self):
        r = S.feedback_experiment()
        self.assertEqual(r["true"], 0.3)
        self.assertAlmostEqual(100 * r["eligible"], 60.8, delta=0.051)
        self.assertEqual(r["holdout_n"], 308)
        self.assertAlmostEqual(r["rate_contacted"], 0.1707, delta=0.00005)
        self.assertAlmostEqual(r["rate_not"], 0.1075, delta=0.00005)
        self.assertAlmostEqual(r["rate_hold"], 0.2403, delta=0.00005)
        self.assertAlmostEqual(r["naive"], -0.588, delta=HALF)
        self.assertAlmostEqual(1 - 0.1707 / 0.1075, -0.588, delta=HALF)       # printed rates are self-consistent
        self.assertAlmostEqual(r["holdout_est"], 0.290, delta=HALF)
        self.assertAlmostEqual(1 - 0.1707 / 0.2403, 0.290, delta=HALF)
        # retraining on the campaign period
        self.assertAlmostEqual(r["true_rate"], 0.184, delta=HALF)
        self.assertAlmostEqual(r["pred_before"], 0.187, delta=HALF)
        self.assertAlmostEqual(r["pred_after"], 0.142, delta=HALF)
        self.assertAlmostEqual(100 * r["share_before"], 60.8, delta=0.051)
        self.assertAlmostEqual(100 * r["share_after"], 45.7, delta=0.051)
        self.assertAlmostEqual(r["profit_before"], 244492, delta=0.51)
        self.assertAlmostEqual(r["profit_after"], 232439, delta=0.51)
        self.assertAlmostEqual(100 * (1 - 232439 / 244492), 4.9, delta=0.051)
        self.assertAlmostEqual(r["holdout_cost"], 24300, delta=0.51)
        self.assertAlmostEqual(100 * 24300 / 244492, 9.9, delta=0.051)

    def test_many_seeds(self):
        r = S.feedback_seeds()
        self.assertAlmostEqual(r["mean"], 0.303, delta=HALF)
        self.assertAlmostEqual(r["sd"], 0.083, delta=HALF)
        self.assertAlmostEqual(r["coverage"], 0.92)
        self.assertAlmostEqual(r["naive_mean"], -0.684, delta=HALF)
        self.assertLess(r["naive_max"], 0)                          # the naive estimate has the wrong sign every time
        r2 = S.feedback_seeds(holdout=0.2)
        self.assertAlmostEqual(r2["mean"], 0.309, delta=HALF)
        self.assertAlmostEqual(r2["sd"], 0.065, delta=HALF)
        self.assertAlmostEqual(S.feedback_experiment(0, 0.2)["holdout_cost"], 49256, delta=0.51)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestGateway(unittest.TestCase):
    def test_router_worked_example(self):
        acc, cost, large = S_raw.router(1.0, S_raw.SEP, S_raw.HARD, S_raw.ACC, S_raw.COSTS)
        self.assertAlmostEqual(1 - S_raw.phi(1), 0.158655, places=6)
        self.assertAlmostEqual(0.158655 * 0.97 + 0.841345 * 0.95, 0.953173, places=6)
        self.assertAlmostEqual(0.841345 * 0.85 + 0.158655 * 0.40, 0.778605, places=6)
        self.assertAlmostEqual(0.7 * 0.953173 + 0.3 * 0.778605, 0.900803, places=6)
        self.assertAlmostEqual(acc, 0.900803, places=6)
        self.assertAlmostEqual(0.7 * 0.158655 + 0.3 * 0.841345, 0.363462, places=6)
        self.assertAlmostEqual(large, 0.363462, places=6)
        self.assertAlmostEqual(0.1 + 0.363462 * 10 + 0.636538 * 1, 4.371, delta=HALF)
        self.assertAlmostEqual(cost, 4.371, delta=HALF)
        sim = S.router_sim()
        self.assertAlmostEqual(sim["accuracy"], 0.9007, delta=0.00005)
        self.assertAlmostEqual(sim["cost"], 4.376, delta=HALF)
        self.assertAlmostEqual(100 * sim["large"], 36.4, delta=0.051)
        self.assertAlmostEqual(100 * 4.371 / 10, 43.7, delta=0.051)

    def test_frontier_and_figure(self):
        r = S_raw.router_frontier()
        self.assertAlmostEqual(r["small"][0], 0.785, places=9)
        self.assertAlmostEqual(r["large"][0], 0.934, places=9)
        pts = [(round(c, 2), round(a, 3)) for a, c, _ in r["points"]]
        for got in figure_points("route:router").values():
            self.assertEqual(got, pts)
        for got in figure_points("route:single").values():
            self.assertEqual(got, [(1.0, 0.785), (10.0, 0.934)])

    def test_cache_and_guardrails(self):
        c = S.cache_example()
        self.assertAlmostEqual(c["p95_none"], 4.55, delta=0.0051)
        self.assertAlmostEqual(c["level"], 0.9167, delta=0.00005)
        self.assertAlmostEqual(0.55 / 0.6, 0.9167, delta=0.00005)
        self.assertAlmostEqual(c["p95_cache"], 3.99, delta=0.0051)
        self.assertAlmostEqual(c["p95_sim"], 3.99, delta=0.0051)
        self.assertAlmostEqual(c["mean_none"], 2.27, delta=0.0051)
        self.assertAlmostEqual(c["mean_cache"], 1.36, delta=0.0051)
        self.assertAlmostEqual(c["mean_sim"], 1.36, delta=0.0051)
        g = S_raw.guardrail_example()
        self.assertAlmostEqual(g["blocked"], 0.0396, places=9)
        self.assertAlmostEqual(g["passed"], 0.02, places=9)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestQueues(unittest.TestCase):
    def test_mm1_worked_example(self):
        for lam, mean, tail in ((10, 100, 300), (16, 250, 749), (18, 500, 1498)):
            self.assertAlmostEqual(1000 / (20 - lam), mean, places=9)
            self.assertAlmostEqual(1000 * math.log(20) / (20 - lam), tail, delta=0.51)
            self.assertAlmostEqual(1000 * S_raw.p95(1, lam, 20), tail, delta=0.51)
        self.assertAlmostEqual(math.log(20), 2.996, delta=HALF)
        self.assertAlmostEqual(18 / 16, 1.125)                                # 12.5% more traffic doubles latency
        self.assertAlmostEqual(500 / 50, 10)                                  # summary: mean 10x, p95 30x the service time
        self.assertAlmostEqual(1498 / 50, 30, delta=0.05)

    def test_capacity_table(self):
        want = {6: (0.833, 0.588, 212, 211, 112), 7: (0.714, 0.324, 163, 163, 76), 8: (0.625, 0.167, 154, 154, 63),
                10: (0.500, 0.036, 150, 151, 50)}
        for row in S.capacity_table():
            rho, wait, p, se, sd = want[row["c"]]
            self.assertAlmostEqual(row["rho"], rho, delta=HALF)
            self.assertAlmostEqual(row["wait"], wait, delta=HALF)
            self.assertAlmostEqual(row["p95"], p, delta=0.51)
            self.assertAlmostEqual(row["sim_exp"], se, delta=0.51)
            self.assertAlmostEqual(row["sim_det"], sd, delta=0.51)
        self.assertAlmostEqual(1000 * math.log(20) / 20, 150, delta=0.51)    # p95 of the service time alone

    def test_pooling_figure(self):
        pts = S_raw.pooling_points()
        for c in (1, 8):
            for got in figure_points(f"pool:c{c}").values():
                self.assertEqual(got, [(float(r), float(v)) for r, v in pts[c]])

    def test_fanout(self):
        r = S.fanout()
        self.assertAlmostEqual(r["formula"], 0.634, delta=HALF)
        self.assertAlmostEqual(r["simulated"], 0.635, delta=HALF)
        self.assertAlmostEqual(100 * r["hedged"], 0.995, delta=0.00051)
        self.assertAlmostEqual(100 * r["hedged_sim"], 1.03, delta=0.0051)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestDebtAndEstimates(unittest.TestCase):
    @reference_numbers
    def test_stale_threshold(self):
        r = S.cace_experiment()
        self.assertAlmostEqual(r["break_even"], 0.139, delta=HALF)
        self.assertAlmostEqual(r["true_rate"], 0.185, delta=HALF)
        want = {"v1": (0.666, 0.179, 65.3, 61670), "v2": (0.689, 0.456, 93.9, 57163), "v3": (0.690, 0.181, 57.9, 74191)}
        for k, (auc, mean, share, profit) in want.items():
            self.assertAlmostEqual(r[k]["auc"], auc, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["mean"], mean, delta=HALF, msg=k)
            self.assertAlmostEqual(100 * r[k]["share"], share, delta=0.051, msg=k)
            self.assertAlmostEqual(r[k]["profit"], profit, delta=0.51, msg=k)
        self.assertAlmostEqual(100 * (1 - 57163 / 61670), 7.3, delta=0.051)
        self.assertAlmostEqual(r["v3"]["profit"], 74191, delta=0.51)          # same as the model of the problem-framing chapter

    def test_estimates(self):
        a = S_raw.assistant_estimate()
        self.assertEqual(a["calls"], 80000)
        self.assertAlmostEqual(a["avg_rps"], 2.22, delta=0.0051)
        self.assertAlmostEqual(a["peak_rps"], 6.67, delta=0.0051)
        self.assertAlmostEqual(a["concurrent"], 26.7, delta=0.051)
        self.assertAlmostEqual(6.67 * 4, 26.7, delta=0.051)
        self.assertEqual(a["tokens_day"], 144_000_000)
        self.assertAlmostEqual(a["cost_day"], 720)
        self.assertAlmostEqual(80000 * 1500 * 3 / 1e6, 360)
        self.assertAlmostEqual(80000 * 300 * 15 / 1e6, 360)
        self.assertAlmostEqual(a["cost_month"], 21600)
        self.assertAlmostEqual(a["per_call"], 0.009)
        b = S_raw.scoring_estimate()
        self.assertEqual(b["bytes"], 24_000_000)
        self.assertEqual(b["seconds"], 5.0)
        self.assertEqual(b["year_bytes"], 2_920_000_000)


if __name__ == "__main__":
    unittest.main()
