"""Reproduce every number printed in the chapter "Monitoring, Observability and Continuous Improvement" (NumPy, SciPy and
scikit-learn in code/.venv). Drift speeds, the serving bug, feedback rates and prices are assumptions stated in the chapter."""
import math
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import monitoring as M_raw
    from aiguide.memo import memo_module
    M = memo_module(M_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def close(test, got, want, digits):
    test.assertEqual(round(got, digits), want, (got, want))


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestHandExamples(unittest.TestCase):
    def test_psi_terms(self):
        terms = M.psi_hand()
        for got, want in zip(terms, [0.0405, 0.0, 0.0112, 0.0203]):
            close(self, got, want, 4)
        close(self, sum(terms), 0.0720, 4)
        e, a = M.HAND_REF, M.HAND_CUR
        self.assertAlmostEqual(float(np.sum((a - e) * np.log(a / e))), sum(terms), places=12)
        close(self, math.log(1.5), 0.4055, 4)

    def test_ks(self):
        r = M.ks_hand()
        self.assertAlmostEqual(r["D"], 0.4, places=12)
        self.assertAlmostEqual(r["scipy_D"], 0.4, places=12)
        close(self, r["p"], 0.873, 3)
        self.assertEqual(r["p"], 110 / 126)     # exact: 110 of the C(10, 5) = 252 / 2 orderings

    def test_calibration_z(self):
        y = np.array([1, 0, 0, 1])
        s = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertEqual(M.calibration_z(y, s), 0.0)

    def test_burn_rate(self):
        self.assertAlmostEqual(M.burn_rate(36, 1000, 0.999), 36.0, places=9)
        self.assertAlmostEqual(14.4 * 1 / (30 * 24), 0.02, places=12)
        self.assertAlmostEqual(36 * 1 / (30 * 24), 0.05, places=12)
        self.assertAlmostEqual(0.001 * 30 * 24 * 60, 43.2, places=9)

    def test_trace(self):
        cost, latency = M.trace_cost(M.TRACE, M.PRICE_IN, M.PRICE_OUT)
        self.assertAlmostEqual(cost, 0.00343, places=12)
        self.assertEqual(latency, 2950)
        self.assertEqual((2400 + 3100) * 0.5 / 1e6, 0.00275)
        self.assertEqual((60 + 280) * 2.0 / 1e6, 0.00068)
        self.assertEqual(180 + 640 + 420 + 1650, 2890)
        self.assertEqual(640 + 1650, 2290)
        self.assertEqual(2950 - 2890, 60)

    def test_feedback_bias(self):
        r = M.feedback_bias()
        close(self, r["observed"], 0.444, 3)
        close(self, r["feedback_rate"], 0.036, 3)
        self.assertAlmostEqual(0.8 * 0.02, 0.016, places=12)
        self.assertAlmostEqual(0.2 * 0.10, 0.020, places=12)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestDrift(unittest.TestCase):
    def test_psi_null(self):
        want = {500: (0.0201, 0.0198, 0.0380, 0.0372), 1000: (0.0107, 0.0108, 0.0202, 0.0203),
                5000: (0.0036, 0.0036, 0.0066, 0.0068)}
        for n, (mean, theory, p95, tp95) in want.items():
            r = M.psi_null(5000, n)
            close(self, r["mean"], mean, 4)
            close(self, r["theory"], theory, 4)
            close(self, r["p95"], p95, 4)
            close(self, r["theory_p95"], tp95, 4)

    def test_null_expectations_in_text(self):
        self.assertAlmostEqual(3 * (1 / 100 + 1 / 100), 0.06, places=12)
        self.assertAlmostEqual(3 * (1 / 10000 + 1 / 10000), 0.0006, places=12)
        self.assertAlmostEqual(9 * (1 / 1000 + 1 / 1000), 0.018, places=12)

    def test_large_n(self):
        r = M.ks_large_n()
        self.assertEqual(f"{r[1000]['p']:.1e}", "1.6e-04")
        self.assertEqual(f"{r[10000]['p']:.1e}", "1.6e-13")
        self.assertEqual(f"{r[100000]['p']:.1e}", "1.3e-85")
        for n, want in ((1000, 0.053), (10000, 0.018), (100000, 0.012)):
            close(self, r[n]["psi"], want, 3)

    def test_scenarios(self):
        r = M.drift_scenarios()
        cov = {0: (0.002, 0.003, -0.43, 0.16), 1: (0.911, 0.005, 0.34, 0.16), 3: (2.433, 0.009, -0.49, 0.12),
               6: (4.296, 0.039, 1.00, 0.17), 12: (6.725, 0.126, 2.50, 0.20)}
        con = {0: (0.002, 0.003, -0.43, 0.16), 1: (0.006, 0.004, -1.17, 0.14), 3: (0.003, 0.005, -2.90, 0.31),
               6: (0.007, 0.004, -3.96, 1.57), 12: (0.007, 0.004, -6.24, 10.96)}
        for name, want in (("covariate", cov), ("concept", con)):
            for t, (pl, ps, z, reg) in want.items():
                row = r[name][t]
                close(self, row["psi_login"], pl, 3)
                close(self, row["psi_score"], ps, 3)
                close(self, row["z"], z, 2)
                close(self, 100 * row["regret"], reg, 2)
                self.assertEqual(row["known_at"], t + 2)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestSliceMonitor(unittest.TestCase):
    def test_bug_size(self):
        b = M.slice_bias_size()
        close(self, b["share"], 0.100, 3)
        close(self, b["true"], 0.237, 3)
        close(self, b["buggy"], 0.178, 3)
        self.assertEqual(b["per_month"], 502)
        for m, want in ((1, 3.45), (2, 4.88), (3, 5.98)):
            close(self, M.expected_z(m, b["per_month"], b["true"], b["buggy"]), want, 2)
        # the slice sample size quoted from the MLOps chapter (sec:mlops:3) must be the 400 printed there
        from aiguide import mlops
        self.assertAlmostEqual(mlops.slice_sample_size(0.20, 0.06), 400, delta=1e-9)
        self.assertLessEqual(400, b["per_month"])                      # one month of serving supplies that many
        root = Path(__file__).resolve().parents[2]
        for lang in ("vi", "en"):
            text = (root / "book/parts/ai-engineering/monitoring" / f"{lang}.tex").read_text(encoding="utf-8")
            self.assertIn("about $400$" if lang == "en" else "khoảng $400$", text)
            self.assertNotIn("$504$", text)

    def test_threshold_table(self):
        r = M.slice_table()
        want = {2.0: (0.975, 2, 1.0), 3.0: (0.275, 2, 0.95), 4.0: (0.02, 3, 0.87)}
        for z, (false, med, by3) in want.items():
            close(self, r[z]["false_year"], false, 3)
            self.assertEqual(r[z]["median_month"], med)
            close(self, r[z]["by3"], by3, 3)
        for z, want in ((2, 1.000), (3, 0.418), (4, 0.013)):
            close(self, M.independent_false_alarm(z, 200), want, 3)
        close(self, 2 * (1 - 0.5 * (1 + math.erf(3 / math.sqrt(2)))), 0.0027, 4)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestLLM(unittest.TestCase):
    def test_feedback_sim(self):
        r = M.feedback_sim()
        close(self, r["observed"], 0.457, 3)
        self.assertEqual(r["rated"], 3527)
        close(self, r["audit"], 0.795, 3)
        close(self, r["low"], 0.739, 3)
        close(self, r["high"], 0.851, 3)

    def test_cost_tail(self):
        r = M.cost_tail()
        close(self, r["mean"], 0.00447, 5)
        close(self, r["median"], 0.00343, 5)
        close(self, r["p99"], 0.01228, 5)
        close(self, r["top1_share"], 0.031, 3)
        self.assertEqual(r["max_rounds"], 14)
        close(self, r["mean"] / r["median"] - 1, 0.30, 2)      # "a median budget falls about 30% short"


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestFeedbackLoop(unittest.TestCase):
    def test_policies(self):
        r = M.feedback_table()
        want = {"frozen": (0.35, 0.594, 0.184, 0.0), "naive": (3.88, 0.436, 0.140, 0.0),
                "holdout": (3.82, 0.575, 0.187, 9.69), "aware": (1.33, 0.550, 0.168, 0.0)}
        for pol, (reg, share, mean, cost) in want.items():
            close(self, 100 * r[pol]["mean_regret"], reg, 2)
            close(self, r[pol]["share2"], share, 3)
            close(self, r[pol]["mean2"], mean, 3)
            close(self, 100 * r[pol]["holdout_cost"], cost, 2)
        close(self, 100 * r["naive"]["regret"][1], 5.83, 2)
        close(self, 100 * r["naive"]["regret"][2], 3.11, 2)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestIncident(unittest.TestCase):
    def test_null_rate(self):
        r = M.null_rate_alarm()
        close(self, r["expected_missing"], 7.75, 2)
        self.assertEqual(f"{r['false_day']:.1e}", "3.6e-04")
        close(self, r["false_year"], 0.123, 3)
        self.assertEqual(round(5000 / 30), 167)

    def test_fill_bug(self):
        r = M.fill_bug_cost()
        close(self, r["share"], 0.0464, 4)
        close(self, r["score_ok"], 0.289, 3)
        close(self, r["score_bug"], 0.154, 3)
        close(self, 100 * r["regret"], 1.82, 2)


if __name__ == "__main__":
    unittest.main()
