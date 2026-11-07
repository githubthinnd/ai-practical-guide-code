"""Reproduce every number printed in the chapter "Privacy and Data Protection" (NumPy and scikit-learn in code/.venv).
Budgets, scaling ranges and the identifier format are assumptions stated in the chapter."""
import math
import unittest

try:
    import numpy as np
    from aiguide import privacy as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def close(test, got, want, digits):
    test.assertEqual(round(got, digits), want, (got, want))


@unittest.skipUnless(HAVE, "numpy/scikit-learn not installed; run `make venv`")
class TestMinimisation(unittest.TestCase):
    def test_table(self):
        r = P.minimisation_table()
        close(self, r["all"], 0.6900, 4)
        close(self, r["no_region"], 0.6898, 4)
        close(self, r["coarse"], 0.6863, 4)
        close(self, r["all"] - r["coarse"], 0.0037, 4)


@unittest.skipUnless(HAVE, "numpy/scikit-learn not installed; run `make venv`")
class TestReidentification(unittest.TestCase):
    def test_uniqueness(self):
        r = P.uniqueness()
        self.assertEqual((r["region+plan"]["classes"], r["region+plan"]["unique"]), (12, 0.0))
        self.assertEqual(r["+tenure"]["classes"], 675)
        close(self, 100 * r["+tenure"]["unique"], 2.46, 2)
        self.assertEqual(r["+tenure+spend"]["classes"], 3697)
        close(self, 100 * r["+tenure+spend"]["unique"], 57.04, 2)

    def test_k_anonymity(self):
        r = P.k_anonymity()
        self.assertEqual((r["classes"], r["k"]), (328, 1))
        close(self, 100 * r["small_share"], 6.58, 2)
        close(self, 100 * r["homogeneous_share"], 8.46, 2)

    def test_pseudonyms(self):
        r = P.pseudonym_attack()
        self.assertEqual((r["plain"], r["keyed"], r["candidates"]), (1.0, 0.0, 100000))


@unittest.skipUnless(HAVE, "numpy/scikit-learn not installed; run `make venv`")
class TestDifferentialPrivacy(unittest.TestCase):
    def test_laplace(self):
        r = P.laplace_example()
        self.assertEqual(r["scale"], 2.0)
        close(self, r["sd"], 2.83, 2)
        close(self, r["half95"], 5.99, 2)
        close(self, math.log(20), 3.00, 2)
        close(self, P.differencing_attack()["bound"] * 100, 62.2, 1)

    def test_differencing(self):
        self.assertEqual(P.churned_count(), 900)
        r = P.differencing_attack()
        close(self, r["exact"], 0.6106, 4)
        close(self, r["bound"], 0.6225, 4)
        close(self, r["sim"], 0.609, 3)
        close(self, math.exp(-0.25), 0.7788, 4)

    def test_budget(self):
        r = P.budget_split()
        self.assertAlmostEqual(r["each"], 0.1, places=12)
        self.assertAlmostEqual(r["scale_each"], 10.0, places=9)

    def test_accounting(self):
        s = P.sigma_for_epsilon(200, 1.0, 1e-5)
        self.assertAlmostEqual(P.zcdp_epsilon(200, s, 1e-5), 1.0, places=9)
        close(self, s, 69.30, 2)
        rho = 200 / (2 * s ** 2)
        close(self, rho, 0.0208, 4)
        close(self, math.log(1e5), 11.51, 2)

    def test_dp_gd(self):
        r = P.dp_gd_table()
        want = {(3500, math.inf): (0.0, 0.6884), (3500, 8.0): (9.76, 0.6882), (3500, 2.0): (35.35, 0.6864),
                (3500, 1.0): (69.30, 0.6812), (3500, 0.5): (137.18, 0.6646), (350, math.inf): (0.0, 0.6851),
                (350, 8.0): (9.76, 0.6769), (350, 2.0): (35.35, 0.6279), (350, 1.0): (69.30, 0.5972),
                (350, 0.5): (137.18, 0.5747)}
        for k, (sig, a) in want.items():
            close(self, r[k]["sigma"], sig, 2)
            close(self, r[k]["auc"], a, 4)
        close(self, r[(3500, math.inf)]["auc"] - r[(3500, 1.0)]["auc"], 0.007, 3)
        close(self, r[(350, math.inf)]["auc"] - r[(350, 1.0)]["auc"], 0.088, 3)


@unittest.skipUnless(HAVE, "numpy/scikit-learn not installed; run `make venv`")
class TestFederated(unittest.TestCase):
    def test_table(self):
        r = P.federated_table()
        self.assertEqual(r["sizes"], {"north": 1258, "central": 854, "south": 1035, "highlands": 353})
        for g, want in (("north", 0.6805), ("central", 0.6768), ("south", 0.6834), ("highlands", 0.6554)):
            close(self, r["local"][g], want, 4)
        close(self, r["fedavg"], 0.6840, 4)
        close(self, r["central"], 0.6837, 4)

    def test_leak(self):
        r = P.gradient_leak()
        self.assertLess(r["max_error"], 1e-12)
        self.assertTrue(r["label_from_sign"])


class TestLegalArithmetic(unittest.TestCase):
    def test_fines(self):
        self.assertAlmostEqual(0.05 * 200, 10.0, places=12)          # VND billion, cross-border transfer
        self.assertAlmostEqual(10 * 0.5, 5.0, places=12)             # VND billion, selling data
        self.assertEqual(max(20, 0.04 * 300), 20)                    # EUR million
        self.assertAlmostEqual(0.04 * 300, 12.0, places=12)
        self.assertAlmostEqual(max(20, 0.04 * 1000), 40.0, places=12)


if __name__ == "__main__":
    unittest.main()
