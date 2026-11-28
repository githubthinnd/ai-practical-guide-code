"""Reproduce every number printed in the chapter "AI System Security" (NumPy, SciPy, scikit-learn and torch in code/.venv).
Attack probabilities, permissions and detector rates are assumptions stated in the chapter."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import security as S_raw
    from aiguide.memo import memo_module
    S = memo_module(S_raw, skip=("supply_chain_demo",))   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def close(test, got, want, digits):
    test.assertEqual(round(got, digits), want, (got, want))


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn/torch not installed; run `make venv`")
class TestThreatModel(unittest.TestCase):
    def test_attack_tree(self):
        r = S.tree_defend()
        close(self, r["root"], 0.2436, 4)
        want = {(1, 1): 0.1769, (1, 2): 0.1769, (2, 1): 0.2053, (2, 2, 1): 0.2136, (2, 2, 2): 0.2386, (3,): 0.2359}
        for k, v in want.items():
            close(self, r["halved"][k], v, 4)
        # hand steps printed in the book
        self.assertAlmostEqual(0.30 * 0.50, 0.15, places=12)
        self.assertAlmostEqual(1 - 0.6 * 0.9, 0.46, places=12)
        self.assertAlmostEqual(0.20 * 0.46, 0.092, places=12)
        self.assertAlmostEqual(0.85 * 0.908 * 0.98, 0.756364, places=12)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn/torch not installed; run `make venv`")
class TestAdversarial(unittest.TestCase):
    def test_linear(self):
        worst, rand = S.linear_worst_case([0.5, -1.0, 0.25, 2.0], 0.1)
        close(self, worst, 0.375, 3)
        close(self, rand, 0.2305, 4)
        close(self, math.sqrt(0.25 + 1 + 0.0625 + 4), 2.3049, 4)
        # a d-dimensional weight vector with entries of size 0.01: worst case grows like d, random like sqrt(d)
        close(self, 1024 * 0.01 * 0.04, 0.4096, 4)
        close(self, math.sqrt(1024) * 0.01 * 0.04, 0.0128, 4)
        self.assertEqual(math.sqrt(1024), 32)

    @reference_numbers
    def test_table(self):
        r = S.adversarial_table()
        want = {0.0: (1.000, 1.000, 1.000), 0.005: (0.998, 0.998, 1.000), 0.01: (0.979, 0.970, 1.000),
                0.02: (0.672, 0.281, 1.000), 0.04: (0.079, 0.001, 0.999)}
        for eps, (f, p, rnd) in want.items():
            close(self, r[eps]["fgsm"], f, 3)
            close(self, r[eps]["pgd"], p, 3)
            close(self, r[eps]["random"], rnd, 3)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn/torch not installed; run `make venv`")
class TestBackdoor(unittest.TestCase):
    def test_backdoor(self):
        r = S.backdoor_experiment()
        want = {0: (0.0, 1.0, 0.000), 10: (0.50, 1.0, 0.903), 20: (0.99, 1.0, 0.944), 40: (1.96, 1.0, 0.994)}
        for k, (share, clean, attack) in want.items():
            close(self, 100 * r[k]["share"], share, 2)
            close(self, r[k]["clean_acc"], clean, 3)
            close(self, r[k]["attack"], attack, 3)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn/torch not installed; run `make venv`")
class TestPrivacyAttacks(unittest.TestCase):
    def test_extraction(self):
        r = S.extraction_experiment()
        self.assertEqual(r["queries"], 7)
        self.assertLess(r["max_logit_error"], 1e-12)
        close(self, r["contact_share"], 0.582, 3)
        for n, want in ((50, 0.781), (200, 0.944), (1000, 0.978)):
            close(self, r[n], want, 3)

    @reference_numbers
    def test_membership(self):
        r = S.membership_experiment()
        want = {"logistic": (0.492, 0.833, 0.835), "forest": (0.710, 1.000, 0.820), "forest_leaf20": (0.516, 0.829, 0.837)}
        for name, (auc, tr, te) in want.items():
            close(self, r[name]["attack_auc"], auc, 3)
            close(self, r[name]["train_acc"], tr, 3)
            close(self, r[name]["test_acc"], te, 3)


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn/torch not installed; run `make venv`")
class TestSupplyChain(unittest.TestCase):
    def test_demo(self):
        r = S.supply_chain_demo()
        self.assertEqual(r["pickle_ran"], 1)
        self.assertTrue(r["weights_only_refused"])
        self.assertTrue(r["loaded_ok"])
        self.assertTrue(r["hash_rejected"])
        self.assertEqual(r["calls_after"], 1)        # neither torch.load nor the hash check ran the payload


@unittest.skipUnless(HAVE, "numpy/scipy/scikit-learn/torch not installed; run `make venv`")
class TestLLMAndLayers(unittest.TestCase):
    def test_adaptive(self):
        r = S.adaptive_attacker()
        for k, want in ((1, 0.020), (10, 0.183), (50, 0.636), (200, 0.982)):
            close(self, r[k], want, 3)

    def test_blast_radius(self):
        r = S.blast_radius()
        self.assertEqual(r["hits"], 100)
        self.assertEqual(r["service"]["per_hit"], 60000)
        self.assertEqual(r["service"]["per_day"], 6_000_000)
        self.assertEqual(r["scoped"]["per_hit"], 12)
        self.assertEqual(r["scoped"]["per_day"], 1200)
        self.assertEqual(r["service"]["per_hit"] // r["scoped"]["per_hit"], 5000)

    def test_layers(self):
        r = S.layered_table()
        for rho, want in ((0.0, 0.0200), (0.5, 0.0515), (0.8, 0.0794)):
            close(self, r[rho]["exact"], want, 4)
            self.assertLess(abs(r[rho]["sim"] - r[rho]["exact"]), 0.001)
        self.assertAlmostEqual(0.10 * 0.20, 0.02, places=12)

    def test_rule_of_three(self):
        exact, short = S.rule_of_three(100)
        close(self, exact, 0.0295, 4)
        self.assertAlmostEqual(short, 0.03, places=12)
        exact, short = S.rule_of_three(300)
        close(self, exact, 0.0099, 4)
        self.assertEqual(math.ceil(math.log(0.05) / math.log(0.99)), 299)
        close(self, math.log(0.05) / math.log(0.99), 298.1, 1)
        close(self, S.rule_of_three(50)[0], 0.058, 3)                # "about 6%" after 50 clean tries
        close(self, -math.log(0.05), 3.0, 1)


if __name__ == "__main__":
    unittest.main()
