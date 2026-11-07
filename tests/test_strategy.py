"""Reproduce every number printed in the chapter "AI Strategy and Operating Models" (NumPy in code/.venv). Projects, costs,
rates and the planted effect are assumptions stated in the chapter."""
import math
import unittest

try:
    import numpy as np  # noqa: F401
    from aiguide import strategy as S_raw
    from aiguide.memo import memo_module
    S = memo_module(S_raw)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def close(test, got, want, digits):
    test.assertEqual(round(got, digits), want, (got, want))


@unittest.skipUnless(HAVE, "numpy not installed; run `make venv`")
class TestPortfolio(unittest.TestCase):
    def test_table(self):
        r = S.portfolio_table()
        want = {"ratio": ([0, 1, 3, 4], 14, 21.65, 0.039, 3.0), "moonshot": ([5, 6], 15, 11.0, 0.425, -15.0),
                "optimal": ([0, 1, 2, 3], 15, 22.4, 0.063, -1.0)}
        for k, (proj, cost, ev, pl, p5) in want.items():
            self.assertEqual(r[k]["projects"], proj)
            self.assertEqual(r[k]["cost"], cost)
            close(self, r[k]["expected"], ev, 2)
            close(self, r[k]["p_loss"], pl, 3)
            self.assertEqual(r[k]["p5"], p5)
        close(self, r["ratio"]["expected"] / r["optimal"]["expected"], 0.97, 2)

    def test_hand_values(self):
        self.assertAlmostEqual(0.15 * 90 - 9, 4.5, places=12)
        self.assertAlmostEqual(0.5 * 25 - 6, 6.5, places=12)
        self.assertAlmostEqual(0.8 * 12 / 3, 3.2, places=12)
        self.assertAlmostEqual(0.15 * 90 / 9, 1.5, places=12)
        self.assertAlmostEqual(0.85 * 5 / 2, 2.125, places=12)
        self.assertEqual(S.best_portfolio([2, 3], [5.0, 4.0], 4), (5.0, (0,)))


@unittest.skipUnless(HAVE, "numpy not installed; run `make venv`")
class TestOrganisation(unittest.TestCase):
    def test_pooling(self):
        r = S.org_table()
        close(self, r["utilisation"], 0.8, 3)
        close(self, r["embedded"], 1.78, 2)
        close(self, r["central"], 0.29, 2)
        close(self, r["embedded"] / r["central"], 6.2, 1)


@unittest.skipUnless(HAVE, "numpy not installed; run `make venv`")
class TestEconomics(unittest.TestCase):
    def test_steady(self):
        self.assertAlmostEqual(S.steady_month(), 780.0, places=6)
        self.assertAlmostEqual(40_000 * (0.025 - 0.004), 840.0, places=6)

    def test_adoption(self):
        r = S.adoption_table()
        want = {(0.01, 0.30): (11.18, 12922, 14, 0.565), (0.05, 0.30): (5.95, 16696, 9, 0.904),
                (0.05, 0.50): (4.52, 18003, 8, 0.985)}
        for k, (t50, v, pb, s12) in want.items():
            close(self, r[k]["t50"], t50, 2)
            self.assertEqual(round(r[k]["npv"]), v)
            self.assertEqual(r[k]["payback"], pb)
            close(self, r[k]["share12"], s12, 3)
        self.assertEqual(round(r[(0.05, 0.50)]["npv"] - r[(0.01, 0.30)]["npv"]), 5081)
        self.assertEqual(round(2.8 * 40_000 / 60), 1867)

    def test_npv_formula(self):
        self.assertAlmostEqual(S.npv([0, 112], 0.12 * 0 + (1.12 ** 12 - 1)), 100.0, places=9)
        close(self, (1.12) ** (1 / 12) - 1, 0.00949, 5)


@unittest.skipUnless(HAVE, "numpy not installed; run `make venv`")
class TestMeasurement(unittest.TestCase):
    def test_did(self):
        r = S.did_seeds()
        close(self, r["naive"]["mean"], -2.80, 2)
        close(self, r["naive"]["sd"], 0.13, 2)
        close(self, r["did"]["mean"], -1.01, 2)
        close(self, r["did"]["sd"], 0.18, 2)
        close(self, r["placebo"]["mean"], -0.02, 2)
        close(self, r["placebo"]["sd"], 0.25, 2)
        self.assertAlmostEqual(-0.15 * 12, -1.8, places=12)
        self.assertEqual(S.did(10, 8, 10, 9), -1)


if __name__ == "__main__":
    unittest.main()
