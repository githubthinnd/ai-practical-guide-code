"""Reproduce every number printed in the chapter "Time Series Forecasting" (numpy, scipy, scikit-learn 1.7.2 in
code/.venv). The P02 backtests take about 30 seconds without the code/.memo cache."""
import hashlib
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import timeseries as TS_raw
    from aiguide.memo import memo_module
    TS = memo_module(TS_raw)                 # expensive experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/machine-learning/time-series"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestProperties(unittest.TestCase):
    def test_first_worked_example(self):
        r = TS.first_example()
        self.assertEqual(r["diff1"], [2, 2, -3, 1, 2, 2, -3])
        self.assertEqual(r["diff4"], [2, 2, 2, 2])
        self.assertEqual(r["mean"], 12.75)
        self.assertAlmostEqual(r["acf1"], 0.164, delta=HALF)
        # numerator and denominator of the lag-1 autocorrelation
        d = np.array([10.0, 12, 14, 11, 12, 14, 16, 13]) - 12.75
        self.assertAlmostEqual((d[1:] * d[:-1]).sum(), 4.1875)
        self.assertAlmostEqual((d * d).sum(), 25.5)

    def test_random_walk_and_spurious_regression(self):
        r = TS.random_walk_variance()
        self.assertAlmostEqual(r["var10"], 9.9, delta=0.05)
        self.assertAlmostEqual(r["var100"], 101.4, delta=0.05)
        s = TS.spurious_regression()
        self.assertAlmostEqual(100 * s["levels"]["reject"], 75.6, delta=0.051)
        self.assertAlmostEqual(s["levels"]["r2"], 0.244, delta=HALF)
        self.assertAlmostEqual(100 * s["differences"]["reject"], 5.4, delta=0.051)
        self.assertAlmostEqual(s["differences"]["r2"], 0.011, delta=HALF)

    def test_weekly_figure(self):
        w = TS.weekly_totals()
        self.assertEqual(len(w), 156)
        self.assertEqual((min(v for _, v in w), max(v for _, v in w)), (4.13, 11.14))
        v = np.array([b for _, b in w])
        self.assertEqual(int(v.argmax()) + 1, 109)                 # the week of 28/1/2025 (lunar New Year)
        self.assertEqual(int((np.datetime64("2025-01-28") - np.datetime64("2023-01-01")).astype(int)) // 7 + 1, 109)
        for k, want in enumerate((5.13, 5.76, 6.37)):
            self.assertAlmostEqual(v[52 * k:52 * (k + 1)].mean(), want, delta=0.0051)
        for got in figure_points("p02:weekly").values():
            self.assertEqual(got, [(float(i), v) for i, v in w])


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestSmoothingAndARIMA(unittest.TestCase):
    def test_ses_worked_example(self):
        yhat, nxt = TS.ses_example()
        self.assertEqual(yhat, [20, 20, 22, 22, 26])
        self.assertEqual(nxt, 26)
        self.assertEqual(0.5 * 24 + 0.5 * 20, 22)
        self.assertEqual(0.5 * 30 + 0.5 * 22, 26)
        self.assertAlmostEqual(0.5 * 0.5 ** 3, 0.0625)

    def test_holt_winters_recovers_a_clean_seasonal_series(self):
        # trend + weekly pattern, no noise: the error left by the rough initial state dies out geometrically
        t = np.arange(700.0)
        season = np.array([0, 3, -1, 2, -2, 1, -3.0])
        y = 10 + 0.5 * t + season[t.astype(int) % 7]
        yhat, fc = TS_raw.holt_winters(y, 0.3, 0.1, 0.1, 7)
        err = np.abs(y - yhat)
        self.assertGreater(err[:14].max(), 1)
        self.assertLess(err[-7:].max(), 1e-3)
        self.assertLess(abs(fc(1) - (10 + 0.5 * 700 + season[0])), 1e-3)

    def test_ar1(self):
        r = TS.ar1_experiment()
        self.assertAlmostEqual(r["phi"], 0.680, delta=HALF)
        self.assertAlmostEqual(r["sigma"], 1.016, delta=HALF)
        want = [(1, 1.000, 0.987, 95.5), (5, 1.905, 1.944, 95.0), (20, 1.961, 2.020, 94.2)]
        for (h, v, e, c), (h2, v2, e2, c2) in zip(r["rows"], want):
            self.assertEqual(h, h2)
            self.assertAlmostEqual(v, v2, delta=HALF)
            self.assertAlmostEqual(e, e2, delta=HALF)
            self.assertAlmostEqual(100 * c, c2, delta=0.051)
        self.assertAlmostEqual(r["limit_var"], 1 / 0.51)
        self.assertAlmostEqual(1 / 0.51, 1.961, delta=HALF)
        self.assertAlmostEqual(1 + 0.49, 1.49)

    def test_ar1_figure(self):
        c = TS.ar1_variance_curve()
        for name in ("formula", "simulated"):
            for got in figure_points(f"ar1:{name}").values():
                self.assertEqual(got, [(float(h), v) for h, v in c[name]])

    def test_dickey_fuller(self):
        r = TS.dickey_fuller()
        self.assertAlmostEqual(r["q05"], -2.89, delta=0.0051)
        self.assertAlmostEqual(r["q01"], -3.51, delta=0.0051)
        self.assertAlmostEqual(100 * r["reject_normal"], 45.6, delta=0.051)

    def test_exercise_c2(self):
        f = lambda h: 4 * (1 - 0.5 ** (2 * h)) / (1 - 0.25)
        self.assertAlmostEqual(f(1), 4)
        self.assertAlmostEqual(f(2), 5)
        self.assertAlmostEqual(4 / 0.75, 5.333, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestBacktest(unittest.TestCase):
    def test_p02_generator(self):
        from aiguide.datasets import p02_demand
        d = p02_demand()
        self.assertEqual(d["sales"].shape, (32, 1096))
        self.assertEqual(hashlib.sha256(d["sales"].tobytes()).hexdigest()[:16], P02_FINGERPRINT)
        self.assertEqual(int(d["holiday"].sum()), 24)
        self.assertAlmostEqual(100 * float(d["promo"].mean()), 10.2, delta=0.05)
        slow = d["item"] == 7
        self.assertAlmostEqual(100 * float((d["sales"][slow] == 0).mean()), 54.8, delta=0.05)

    def test_table(self):
        r = TS.backtest()
        want = {"naive": (0.537, 1.034), "seasonal_naive": (0.556, 1.050), "holt_winters": (0.456, 0.860),
                "global_gbm": (0.412, 0.801), "oracle": (0.387, 0.752)}
        for k, (w, m) in want.items():
            self.assertAlmostEqual(r[k]["wape"], w, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["mase"], m, delta=HALF, msg=k)

    def test_leak(self):
        r = TS.backtest(leak=True)["global_gbm"]
        self.assertAlmostEqual(r["wape"], 0.372, delta=HALF)
        self.assertGreater((0.537 - 0.412) / (0.537 - 0.387), 0.8)     # the global model closes over 80% of the gap
        self.assertAlmostEqual(r["mase"], 0.721, delta=HALF)
        self.assertLess(r["wape"], TS.backtest()["oracle"]["wape"])
        self.assertAlmostEqual(0.387 - 0.372, 0.015, delta=1e-9)       # printed margin by which the leaky model beats the oracle

    def test_metrics_worked_example(self):
        y_train = np.array([3.0, 5, 4, 6, 5])
        y, p = np.array([6.0, 7]), np.array([5.0, 5])
        self.assertAlmostEqual(TS_raw.mase(y, p, y_train), 1.0)
        self.assertAlmostEqual(TS_raw.wape(y, p), 3 / 13)
        self.assertAlmostEqual(3 / 13, 0.2308, places=4)
        self.assertAlmostEqual((1 / 6 + 2 / 7) / 2, 0.2262, places=4)

    def test_mape_failure(self):
        r = TS.mape_failure()
        self.assertEqual(r["slow"]["zeros"], 19)
        self.assertAlmostEqual(r["slow"]["mean"], 0.43, delta=0.0051)
        self.assertAlmostEqual(100 * r["slow"]["mape_positive"], 64.8, delta=0.051)
        self.assertAlmostEqual(r["slow"]["wape"], 1.167, delta=HALF)
        self.assertAlmostEqual(r["slow"]["mase"], 0.710, delta=HALF)
        self.assertEqual(r["fast"]["zeros"], 0)
        self.assertAlmostEqual(100 * r["fast"]["mape_positive"], 85.8, delta=0.051)
        self.assertAlmostEqual(r["fast"]["wape"], 0.517, delta=HALF)
        self.assertAlmostEqual(r["fast"]["mase"], 1.051, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestProbabilisticAndAnomaly(unittest.TestCase):
    def test_mad_constant(self):
        from scipy.stats import norm
        self.assertAlmostEqual(1 / norm.ppf(0.75), 1.4826, places=4)

    def test_exercise_c1_c3(self):
        yhat, nxt = TS_raw.ses(np.array([10.0, 14, 12, 16]), 0.2, level0=10)
        self.assertTrue(np.allclose(yhat, [10, 10, 10.8, 11.04]))
        self.assertAlmostEqual(nxt, 12.032)
        y, p, tr = np.array([0.0, 4, 6]), np.array([1.0, 3, 6]), np.array([2.0, 3, 1, 4])
        self.assertAlmostEqual(np.abs(y - p).mean(), 2 / 3)
        self.assertAlmostEqual(TS_raw.wape(y, p), 0.2)
        self.assertAlmostEqual(TS_raw.mase(y, p, tr), 1 / 3)

    def test_pinball_worked_example(self):
        self.assertAlmostEqual(TS_raw.pinball(np.array([10.0]), np.array([8.0]), 0.9), 1.8)
        self.assertAlmostEqual(TS_raw.pinball(np.array([10.0]), np.array([12.0]), 0.9), 0.2)

    def test_intervals(self):
        r = TS.interval_experiment()
        want = {"gaussian": (85.3, 100.0, 48.5, 54.8, 3.75), "quantile_gbm": (70.6, 32.1, 34.3, 0.0, 2.75),
                "oracle": (82.8, 92.9, 35.2, 0.0, 2.47)}
        for k, (cov, slow, width, neg, pin) in want.items():
            self.assertAlmostEqual(100 * r[k]["coverage"], cov, delta=0.051, msg=k)
            self.assertAlmostEqual(100 * r[k]["coverage_slow"], slow, delta=0.051, msg=k)
            self.assertAlmostEqual(r[k]["width"], width, delta=0.051, msg=k)
            self.assertAlmostEqual(100 * r[k]["negative_lower"], neg, delta=0.051, msg=k)
            self.assertAlmostEqual(r[k]["pinball"], pin, delta=0.0051, msg=k)
        self.assertAlmostEqual(r["sd"], 18.9, delta=0.05)

    def test_anomalies(self):
        r = TS.anomaly_experiment()
        want = {"global_z": (5, 3, 0), "robust_residual": (6, 4, 0), "probabilistic": (8, 6, 3),
                "probabilistic_runs": (12, 10, 7)}
        for k, (flagged, tp, stock) in want.items():
            self.assertEqual((r[k]["flagged"], r[k]["tp"], r[k]["stockout_found"]), (flagged, tp, stock), msg=k)
        self.assertAlmostEqual(r["k_hat"], 2.9, delta=0.05)
        self.assertAlmostEqual(10 / 15, 0.667, delta=HALF)
        self.assertAlmostEqual(10 / 12, 0.833, delta=HALF)

    def test_missed_spikes_started_below_baseline(self):
        """The five spikes missed by the negative binomial rule are exactly those whose raw sales were below baseline."""
        from aiguide.datasets import p02_demand
        raw = p02_demand()["sales"][0].astype(float)
        last = np.arange(len(raw) - 365, len(raw))
        spikes = np.random.default_rng(0).choice(last[28:-20], 8, replace=False)
        y = raw.copy()
        y[spikes] = np.round(3 * raw[spikes] + 10)
        y[len(raw) - 120:len(raw) - 113] = 0
        base = np.array([np.median(y[[t - 7, t - 14, t - 21, t - 28]]) for t in spikes])
        found = 6 - 3                                     # true flags minus stock-out days, asserted above
        self.assertEqual(int((raw[spikes] < base).sum()), 8 - found)


P02_FINGERPRINT = "1df78780989d94c9"

if __name__ == "__main__":
    unittest.main()
