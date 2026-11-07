"""Reproduce every number printed in the chapter "AI Governance and Compliance" (NumPy, SciPy and scikit-learn in
code/.venv). Risk probabilities and impacts, model sizes and turnovers are assumptions stated in the chapter."""
import unittest

try:
    import numpy as np  # noqa: F401
    from aiguide import governance as G_raw
    from aiguide.memo import memo_module
    G = memo_module(G_raw)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def close(test, got, want, digits):
    test.assertEqual(round(got, digits), want, (got, want))


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestRiskMatrix(unittest.TestCase):
    def test_table(self):
        t = G.matrix_table()
        got = [(r["lp"], r["li"], r["score"], r["expected"]) for r in t]
        self.assertEqual(got, [(3, 4, 12, 1350.0), (2, 5, 10, 800.0), (4, 4, 16, 450.0), (1, 5, 5, 300.0),
                               (4, 3, 12, 120.0), (2, 4, 8, 80.0), (5, 2, 10, 45.0), (5, 2, 10, 24.0)])

    def test_agreement(self):
        r = G.rank_agreement()
        close(self, r["tau"], 0.23, 2)
        self.assertEqual((r["discordant"], r["pairs"]), (9, 28))
        self.assertEqual(len(r["big_ties"]), 3)
        close(self, 1350 / 120, 11.25, 2)
        close(self, 800 / 24, 33.3, 1)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestAudit(unittest.TestCase):
    def test_sample_sizes(self):
        self.assertEqual([G.audit_n(t) for t in (0.05, 0.02, 0.01)], [59, 149, 299])
        self.assertEqual(G.audit_n(0.05, errors=2), 124)
        close(self, G.audit_upper(0, 100), 0.0295, 4)
        close(self, G.audit_upper(3, 200), 0.0383, 4)

    def test_power(self):
        r = G.audit_power()
        want = {100: (10, 0.278), 300: (22, 0.695), 1000: (63, 0.982), 3000: (171, 1.000)}
        for n, (k, p) in want.items():
            self.assertEqual(r[n]["critical"], k)
            close(self, r[n]["power"], p, 3)
            self.assertLessEqual(r[n]["size"], 0.05)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestComputeAndFines(unittest.TestCase):
    def test_compute(self):
        t = G.compute_table()
        self.assertEqual([f"{t[k]['flops']:.1e}" for k in "ABC"], ["8.4e+22", "6.3e+24", "3.6e+25"])
        self.assertEqual([t[k]["over"] for k in "ABC"], [False, False, True])
        close(self, G.tokens_at_threshold(7e10) / 1e12, 23.8, 1)

    def test_fines(self):
        want = {"prohibited": (35e6, 70e6, 3.5e6), "obligations": (15e6, 30e6, 1.5e6), "information": (7.5e6, 10e6, 0.5e6)}
        for tier, (a, b, c) in want.items():
            self.assertAlmostEqual(G.ceiling(tier, 300e6), a, places=3)
            self.assertAlmostEqual(G.ceiling(tier, 1e9), b, places=3)
            self.assertAlmostEqual(G.ceiling(tier, 50e6, sme=True), c, places=3)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn not installed; run `make venv`")
class TestModelCard(unittest.TestCase):
    def test_card(self):
        c = G.p01_card()
        want = {"all": (1500, 0.6900, 0.181, 0.182, 0.579), "north": (550, 0.7008, 0.184, 0.202, 0.584),
                "central": (337, 0.6560, 0.175, 0.175, 0.573), "south": (461, 0.7017, 0.170, 0.158, 0.560),
                "highlands": (152, 0.6874, 0.214, 0.197, 0.638)}
        for g, (n, auc, ms, rate, fl) in want.items():
            self.assertEqual(c[g]["n"], n)
            close(self, c[g]["auc"], auc, 4)
            close(self, c[g]["mean_score"], ms, 3)
            close(self, c[g]["rate"], rate, 3)
            close(self, c[g]["flagged"], fl, 3)
        close(self, c["all"]["auc"] - c["central"]["auc"], 0.034, 3)


if __name__ == "__main__":
    unittest.main()
