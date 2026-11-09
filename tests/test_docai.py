"""Reproduce every number printed in the chapter "Document Processing and Enterprise Knowledge" (numpy in code/.venv).
Field and document accuracies are closed forms; invoices, document types and amount errors are generated from known
models, so the Bayes-optimal accuracy and the undetected-error rate of double entry have exact references."""
import math
import unittest

try:
    import numpy as np
    from aiguide import docai as D
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H1, H2, H3, H4 = 0.051, 0.0051, 0.00051, 0.000051


@unittest.skipUnless(HAVE, "needs numpy")
class TestCompounding(unittest.TestCase):
    def test_document_accuracy(self):
        r = D.document_accuracy()
        self.assertAlmostEqual(r["independent"], 0.8171, delta=H4)
        self.assertAlmostEqual(r["mean_field_acc"], 0.9805, delta=1e-12)
        self.assertAlmostEqual(r["independent_same_mean"], 0.8213, delta=H4)
        self.assertAlmostEqual(r["clean_doc"], 0.9511, delta=H4)
        self.assertAlmostEqual(r["poor_doc"], 0.1969, delta=H4)
        self.assertAlmostEqual(r["clustered"], 0.8757, delta=H4)
        # printed intermediate: 0.9 * 0.9511 + 0.1 * 0.1969
        self.assertAlmostEqual(0.9 * 0.9511 + 0.1 * 0.1969, 0.8757, delta=H4)
        self.assertAlmostEqual(0.9 * 0.995 + 0.1 * 0.85, 0.9805)


@unittest.skipUnless(HAVE, "needs numpy")
class TestExtraction(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(D.normalization_examples(), {"1.234.000": 1234000, "1.234.000 đ": 1234000,
                                                      "1,234,000 VND": 1234000, "1.234,50": None, "12.34": None})
        self.assertEqual(D.normalize_date("05.03.2026"), "2026-03-05")

    def test_experiment(self):
        r = D.extraction_experiment()
        s, u = r["seen"], r["unseen"]
        self.assertAlmostEqual(100 * s["template"]["f1"], 99.6, delta=H1)
        self.assertEqual(s["proximity"]["f1"], 1.0)
        self.assertAlmostEqual(100 * s["raw"]["f1"], 41.7, delta=H1)
        self.assertAlmostEqual(100 * u["template"]["f1"], 19.6, delta=H1)
        self.assertEqual(u["proximity"]["precision"], 1.0)
        self.assertAlmostEqual(100 * u["proximity"]["recall"], 83.3, delta=H1)
        self.assertAlmostEqual(100 * u["proximity"]["f1"], 90.9, delta=H1)
        self.assertEqual(u["proximity_field_recall"], {"invoice_no": 1.0, "date": 1.0, "total": 0.5})
        self.assertAlmostEqual(100 * u["raw"]["f1"], 54.5, delta=H1)
        self.assertAlmostEqual(2 * 1.0 * (5 / 6) / (1 + 5 / 6), 10 / 11)

    def test_find_value(self):
        boxes = [("Tổng cộng", 100, 500, 181, 516), ("1.200.000", 200, 501, 281, 517), ("Thuế GTGT", 100, 470, 181, 486),
                 ("120.000", 200, 471, 263, 487)]
        self.assertEqual(D.find_value(boxes, ("Tổng cộng",), D.PATTERNS["total"]), "1.200.000")


@unittest.skipUnless(HAVE, "needs numpy")
class TestClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = D.classification_experiment()

    def test_curve(self):
        r = self.r
        self.assertAlmostEqual(100 * r["bayes_acc"], 99.2, delta=H1)
        for n, acc in {2: 82.7, 10: 91.2, 50: 97.5, 250: 98.8}.items():
            self.assertAlmostEqual(100 * r["curve"][n], acc, delta=H1)

    def test_routing(self):
        a, m = self.r["routing"]["argmax"], self.r["routing"]["min_cost"]
        self.assertAlmostEqual(100 * a["accuracy"], 99.2, delta=H1)
        self.assertAlmostEqual(100 * m["accuracy"], 98.85, delta=H2)
        self.assertAlmostEqual(a["cost"], 0.0229, delta=H4)
        self.assertAlmostEqual(m["cost"], 0.0156, delta=H4)
        self.assertAlmostEqual(100 * (1 - m["cost"] / a["cost"]), 32.1, delta=H1)
        self.assertAlmostEqual(100 * a["contract_missed"], 0.84, delta=H2)
        self.assertAlmostEqual(100 * m["contract_missed"], 0.23, delta=H2)
        self.assertAlmostEqual(100 * a["sent_to_contract_wrongly"], 0.25, delta=H2)
        self.assertAlmostEqual(100 * m["sent_to_contract_wrongly"], 0.75, delta=H2)

    def test_routing_example(self):
        p = np.array([0.15, 0.25, 0.05, 0.50, 0.05])
        costs = p @ D.ROUTE_COST
        for got, want in zip(costs, (3.10, 0.75, 3.20, 2.75, 3.20)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(D.min_cost_route(p, D.ROUTE_COST), 1)
        self.assertEqual(int(p.argmax()), 3)

    def test_unknown(self):
        u = self.r["unknown"]
        self.assertAlmostEqual(u["auroc_max_posterior"], 0.969, delta=H3)
        self.assertAlmostEqual(u["auroc_loglik"], 0.951, delta=H3)
        self.assertAlmostEqual(u["median_maxpost_in"], 1.0, delta=0.00001)
        self.assertAlmostEqual(u["median_maxpost_new"], 0.80, delta=H2)


@unittest.skipUnless(HAVE, "needs numpy")
class TestQuality(unittest.TestCase):
    def test_stp(self):
        self.assertAlmostEqual(D.stp_rate(), 0.5987, delta=H4)
        self.assertAlmostEqual(D.stp_rate(0.99, 10), 0.9044, delta=H4)

    def test_arithmetic_check(self):
        r = D.arithmetic_check_experiment()
        self.assertAlmostEqual(100 * r["closed_error_rate"], 5.88, delta=H2)
        self.assertAlmostEqual(100 * r["error_rate"], 5.85, delta=H2)
        self.assertEqual(r["detected"], 1.0)
        self.assertEqual(r["undetected_rate"], 0.0)
        self.assertEqual(r["false_flags"], 0.0)
        self.assertTrue(D.amounts_consistent(1200000, 120000, 1320000))
        self.assertFalse(D.amounts_consistent(1200000, 120000, 1320001))

    def test_double_entry(self):
        r = D.double_entry_experiment()
        self.assertAlmostEqual(100 * r["single_error"], 1.0, delta=H2)
        self.assertAlmostEqual(100 * r["mismatch"], 1.98, delta=H2)
        self.assertAlmostEqual(r["undetected"] * 1e6, 2.0)
        self.assertAlmostEqual(r["closed_undetected"] * 1e6, 1.39, delta=H2)
        self.assertAlmostEqual(0.01 ** 2 / 72 * 1e6, 1.39, delta=H2)
        self.assertAlmostEqual(math.comb(8, 1) * 9, 72)


if __name__ == "__main__":
    unittest.main()
