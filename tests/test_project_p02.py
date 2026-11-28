"""Reference solution of P02, milestone 0 (Appendix F): every number printed in book/appendices/project-solutions/p02.
Reuses the chapter's backtest (aiguide.timeseries); about 45 seconds without the code/.memo cache."""
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/project-solutions/p02/vi.tex", "book/appendices/project-solutions/p02/en.tex"]

try:
    import numpy as np  # noqa: F401
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import project_p02 as P_raw
    from aiguide import timeseries as TS_raw
    from aiguide.memo import memo_module
    P, TS = memo_module(P_raw), memo_module(TS_raw)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

ROOT = Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]
H3, H1 = 0.00051, 0.051


def printed(test, *strings):
    for s in strings:
        for t in TEXTS:
            test.assertIn(s, t, msg=s)


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestP02(unittest.TestCase):
    def test_backtest_and_gap(self):
        r = TS.backtest()
        want = {"seasonal_naive": (0.556, 1.050), "holt_winters": (0.456, 0.860), "global_gbm": (0.412, 0.801),
                "oracle": (0.387, 0.752)}
        for k, (w, m) in want.items():
            self.assertAlmostEqual(r[k]["wape"], w, delta=H3, msg=k)
            self.assertAlmostEqual(r[k]["mase"], m, delta=H3, msg=k)
            printed(self, rf"\num{{{w:.3f}}} & \num{{{m:.3f}}}")
        g = lambda k: 100 * P_raw.gap_closed(r[k]["wape"], r["seasonal_naive"]["wape"], r["oracle"]["wape"])
        self.assertAlmostEqual(g("global_gbm"), 85.1, delta=H1)
        self.assertAlmostEqual(g("holt_winters"), 59.0, delta=H1)
        self.assertGreaterEqual(g("global_gbm"), 70)
        printed(self, r"\num{85.1}\%", r"\num{59.0}\%")

    def test_leak_check(self):
        self.assertEqual(P_raw.leak_check(TS.backtest()), [])
        leaky = TS.backtest(leak=True)
        self.assertEqual(P_raw.leak_check(leaky), ["global_gbm"])
        self.assertAlmostEqual(leaky["global_gbm"]["wape"], 0.372, delta=H3)
        printed(self, r"\num{0.372}")

    def test_intervals(self):
        r = P.interval_backtest()
        for got, want in zip(r["k_by_origin"], (4.16, 3.35, 4.40, 4.03)):
            self.assertAlmostEqual(got, want, delta=0.0051)
        printed(self, r"\num{4.16}, \num{3.35}, \num{4.40}", r"\num{4.03}")
        rows = [(r["model"][0.8], (84.0, 82.6, 93.3, 81.0, 83.0, 36.4)),
                (r["model"][0.95], (95.8, 95.4, 98.4, 94.9, 95.1, 56.6)),
                (r["oracle"][0.8], (83.6, 82.2, 93.3, 80.0, 80.4, 34.7))]
        keys = ("coverage", "coverage_fast", "coverage_slow", "pit_fast", "pit_slow")
        for got, want in rows:
            for k, w in zip(keys, want):
                self.assertAlmostEqual(100 * got[k], w, delta=H1, msg=k)
            self.assertAlmostEqual(got["width"], want[5], delta=H1)
            printed(self, " & ".join(rf"$\num{{{w:.1f}}}\%$" for w in want[:5]) + rf" & \num{{{want[5]:.1f}}}")
        self.assertAlmostEqual(r["model"]["pinball"], 1.78, delta=0.0051)
        self.assertAlmostEqual(r["oracle"]["pinball"], 1.60, delta=0.0051)
        printed(self, r"\num{1.78}", r"\num{1.60}")
        # acceptance: fast group inside 75-85%; slow group outside nominally (as is the oracle), inside by randomized PIT
        m = r["model"][0.8]
        self.assertTrue(0.75 <= m["coverage_fast"] <= 0.85)
        self.assertGreater(m["coverage_slow"], 0.85)
        self.assertAlmostEqual(m["coverage_slow"], r["oracle"][0.8]["coverage_slow"])
        self.assertTrue(0.75 <= m["pit_slow"] <= 0.85)


if __name__ == "__main__":
    unittest.main()
