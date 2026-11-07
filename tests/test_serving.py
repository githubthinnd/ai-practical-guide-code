"""Reproduce every number printed in the chapter "Model Deployment and Serving" (numpy in code/.venv). Rates, durations
and prices are illustrative assumptions stated in the chapter."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import serving as S_raw
    from aiguide.memo import memo_module
    S = memo_module(S_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/ai-engineering/deployment-serving"


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy")
class TestListings(unittest.TestCase):
    def test_fifo(self):
        done = S_raw.fifo([0.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0, 1.0], 2)
        self.assertEqual(done.tolist(), [2.0, 2.0, 4.0, 3.0])

    def test_per_arm(self):
        self.assertEqual(S_raw.per_arm(0.01, 0.02), 2530)

    def test_desired(self):
        self.assertEqual(S_raw.desired(4, 0.9, 0.6), 6)          # worked example: 4 * 0.9 / 0.6 = 6
        self.assertEqual(S_raw.desired(6, 0.3, 0.6), 3)

    def test_token_bucket(self):
        b = S_raw.TokenBucket(rate=2, burst=3)
        got = [b.allow(t) for t in (0.0, 0.0, 0.0, 0.0, 0.5, 0.5)]
        self.assertEqual(got, [True, True, True, False, True, False])


@unittest.skipUnless(HAVE, "needs numpy")
class TestPatternsAndService(unittest.TestCase):
    def test_burst(self):
        r = S.burst_experiment()
        self.assertEqual(r["n"], 38816)
        self.assertEqual(r["capacity"], 80)
        self.assertEqual((r["fluid_backlog"], r["fluid_drain"], r["fluid_max_delay"]), (7200, 240, 90))
        self.assertAlmostEqual(100 * r["fail_all"], 59.1, delta=0.051)
        self.assertAlmostEqual(100 * r["fail_burst"], 99.2, delta=0.051)
        self.assertAlmostEqual(r["max_delay"], 85.3, delta=0.051)
        self.assertAlmostEqual(r["drain"], 222, delta=0.51)
        pts = S.burst_points()
        for got in figure_points("burst:resp").values():
            self.assertEqual(got, [(float(t), v) for t, v in pts])
        self.assertEqual(max(v for _, v in pts), 83.2)

    def test_batching(self):
        rows = {r["lam"]: r for r in S.batching_table()}
        self.assertAlmostEqual(rows[50]["single"]["capacity"], 111.1, delta=0.051)
        self.assertEqual(rows[50]["dynamic"]["capacity"], 800)
        want_single = {50: (9.0, 35.7), 100: (35.6, 178.1)}
        for lam, (p50, p99) in want_single.items():
            self.assertAlmostEqual(rows[lam]["single"]["p50"], p50, delta=0.051, msg=lam)
            self.assertAlmostEqual(rows[lam]["single"]["p99"], p99, delta=0.051, msg=lam)
        for lam in (300, 600):
            self.assertTrue(math.isinf(rows[lam]["single"]["p99"]))
        want_dyn = {50: (9.0, 18.8, 1.1), 100: (12.7, 20.7, 1.3), 300: (18.1, 29.0, 3.5), 600: (31.4, 54.4, 12.1)}
        for lam, (p50, p99, b) in want_dyn.items():
            d = rows[lam]["dynamic"]
            self.assertAlmostEqual(d["p50"], p50, delta=0.051, msg=lam)
            self.assertAlmostEqual(d["p99"], p99, delta=0.051, msg=lam)
            self.assertAlmostEqual(d["batch"], b, delta=0.051, msg=lam)
        self.assertAlmostEqual(1 / (0.008 + 0.001), 111.1, delta=0.051)
        self.assertAlmostEqual(32 / (0.008 + 0.032), 800)


@unittest.skipUnless(HAVE, "needs numpy")
class TestReleases(unittest.TestCase):
    def test_canary(self):
        r = S_raw.canary_table()
        self.assertEqual(r["n"], 2530)
        self.assertEqual(r["big_bang_loud"], 12000)
        want = [(0.01, 42.2, 120), (0.05, 8.4, 600), (0.2, 2.1, 2400), (0.5, 0.8, 6000)]
        for row, (f, minutes, loud) in zip(r["rows"], want):
            self.assertEqual(row["f"], f)
            self.assertAlmostEqual(row["minutes"], minutes, delta=0.051)
            self.assertAlmostEqual(row["subtle_harm"], 25.3, delta=1e-9)
            self.assertAlmostEqual(row["loud_harm"], loud, delta=1e-9)
        sim = S.canary_sim()
        self.assertAlmostEqual(100 * sim["false_rollback"], 5.2, delta=0.051)
        self.assertAlmostEqual(100 * sim["missed"], 9.2, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy")
class TestSelfHost(unittest.TestCase):
    def test_selfhost(self):
        r = S_raw.selfhost()
        self.assertEqual((r["b"], r["gpus"]), (43, 14))
        self.assertAlmostEqual(r["tpot_ms"], 29.8, delta=0.051)
        self.assertAlmostEqual(r["per_gpu"], 1443.7, delta=0.051)
        self.assertAlmostEqual(r["full"], 0.38, delta=0.0051)
        self.assertAlmostEqual(r["actual"], 0.97, delta=0.0051)
        self.assertAlmostEqual(r["day_cost"], 672)
        self.assertAlmostEqual(r["api_day"], 414.72, delta=0.0051)
        self.assertAlmostEqual(r["one_gpu_breakeven"], 926, delta=0.51)
        self.assertAlmostEqual(100 * r["one_gpu_breakeven"] / r["per_gpu"], 64, delta=0.51)
        # by hand
        self.assertEqual(math.floor((0.03 * 2e12 - 1.34e10) / 2 ** 30), 43)
        self.assertAlmostEqual(20000 * 0.4 * 86400 / 1e6, 691.2)
        self.assertAlmostEqual(672 / 691.2, 0.97, delta=0.0051)


@unittest.skipUnless(HAVE, "needs numpy")
class TestAutoscaling(unittest.TestCase):
    def test_policies(self):
        r = S.autoscale_experiment()
        self.assertEqual(round(r["oracle_hours"]), 111)
        self.assertEqual((r["peak_need"], r["cycle_need"], r["spike_need"]), (10, 7, 10))
        want = {"static-peak": (240, 0, 0, 0, 0.0), "static-cycle": (168, 15, 15, 0, 2.9), "reactive": (136, 81, 4, 77, 2.8),
                "scheduled": (138, 7, 4, 3, 0.9)}
        for k, (hours, bad, spike, small, share) in want.items():
            v = r[k]
            self.assertEqual(round(v["hours"]), hours, msg=k)
            self.assertEqual((v["bad_minutes"], v["bad_spike"], v["bad_small"]), (bad, spike, small), msg=k)
            self.assertAlmostEqual(100 * v["bad_share"], share, delta=0.051, msg=k)
        self.assertEqual(r["reactive"]["max"], 15)
        self.assertAlmostEqual(100 * (1 - r["reactive"]["hours"] / r["static-peak"]["hours"]), 43, delta=0.51)
        pts = S.autoscale_points()
        for key in ("needed", "reactive"):
            for got in figure_points(f"scale:{key}").values():
                self.assertEqual(got, [(float(m), float(c)) for m, c in pts[key]], msg=key)

    def test_small_scale_p95(self):
        from aiguide.system_design import p95
        got = [round(p95(c, 0.6 * c * 20, 20) * 1000) for c in (1, 2, 3, 4)]
        self.assertEqual(got, [374, 222, 182, 167])
        m = np.arange(1440)
        lam = S_raw.demand(m)
        self.assertEqual((float(lam[180]), float(lam[900])), (20.0, 100.0))
        self.assertEqual((S_raw.need(20.0), S_raw.need(100.0)), (2, 7))


@unittest.skipUnless(HAVE, "needs numpy")
class TestLimitsAndLoadTests(unittest.TestCase):
    def test_abuse(self):
        r = S.abuse_experiment()
        self.assertAlmostEqual(r["none"]["p95_normal"] / 1000, 140, delta=0.51)
        self.assertEqual(r["none"]["rejected_abuser"], 0.0)
        self.assertAlmostEqual(r["shed"]["p95_normal"], 595, delta=0.51)
        self.assertAlmostEqual(100 * r["shed"]["rejected_normal"], 32.7, delta=0.051)
        self.assertAlmostEqual(100 * r["shed"]["rejected_abuser"], 32.8, delta=0.051)
        self.assertAlmostEqual(r["bucket"]["p95_normal"], 186, delta=0.51)
        self.assertAlmostEqual(100 * r["bucket"]["rejected_normal"], 0.01, delta=0.0051)
        self.assertAlmostEqual(100 * r["bucket"]["rejected_abuser"], 89.8, delta=0.051)
        self.assertAlmostEqual(r["formula_p95_normal_only"], 162, delta=0.51)
        self.assertAlmostEqual(r["formula_p95_limited"], 176, delta=0.51)

    def test_coordinated_omission(self):
        r = S.coordinated_omission()
        self.assertEqual(r["stalled_share"], 0.1)
        want = {"true": (14.8, 967.5, 1018.4), "closed": (10.0, 10.0, 1010.0), "corrected": (10.0, 960.1, 1010.0)}
        for k, vals in want.items():
            for p, w in zip((0.5, 0.99, 0.999), vals):
                self.assertAlmostEqual(r[k][p], w, delta=0.051, msg=(k, p))
        self.assertGreater(r["true"][0.99] / r["closed"][0.99], 90)                      # "almost a hundred times"

    def test_error_budget(self):
        r = S_raw.error_budget()
        self.assertAlmostEqual(r["minutes"], 43.2, delta=1e-9)
        self.assertAlmostEqual(r["burn_2pct_1h"], 14.4, delta=1e-9)
        self.assertAlmostEqual(0.02 * 43.2, 0.864, delta=1e-9)
        self.assertAlmostEqual(0.864 * 60, 52, delta=0.51)                               # seconds of full outage


if __name__ == "__main__":
    unittest.main()
