"""Reproduce every number printed in the chapter "The Landscape of Artificial Intelligence" (numpy and scikit-learn in
code/.venv). The vacuum world is solved exactly as a Markov chain; base rates, intervals, doubling times and profits are
closed-form; the book's structure is read from outline/book.outline."""
import math
import unittest

try:
    import numpy as np  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import landscape as L_raw
    from aiguide.memo import memo_module
    L = memo_module(L_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["outline/book.outline"]          # book_structure() reads it
HALF = 0.00051


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestAgentsAndClaims(unittest.TestCase):
    def test_vacuum_world(self):
        r = L.agents_experiment()
        self.assertAlmostEqual(r["reflex_exact"], 1.693, delta=HALF)
        self.assertAlmostEqual(r["reflex_sim"], 1.692, delta=HALF)
        self.assertAlmostEqual(r["random_exact"], 1.105, delta=HALF)
        self.assertAlmostEqual(r["random_sim"], 1.104, delta=HALF)
        self.assertEqual(r["idle_exact"], 0.0)

    def test_base_rate(self):
        self.assertAlmostEqual(L_raw.ppv(0.99, 0.95, 0.01), 0.1667, delta=0.00005)
        self.assertAlmostEqual(0.99 * 0.01, 0.0099, places=12)
        self.assertAlmostEqual(0.05 * 0.99, 0.0495, places=12)

    def test_benchmark_interval(self):
        b = L_raw.benchmark_interval()
        self.assertAlmostEqual(b["se"], 0.03, places=12)
        self.assertAlmostEqual(b["half_width"], 0.0588, delta=0.00005)
        self.assertEqual(b["n_for_2pp"], 865)
        self.assertEqual((round(100 * (0.90 - b["half_width"])), round(100 * (0.90 + b["half_width"]))), (84, 96))
        self.assertAlmostEqual(math.sqrt(0.9 * 0.1 / 100), 0.03, places=12)
        self.assertEqual(round(1 / L_raw.ppv(0.99, 0.95, 0.01)), 6)                 # about 1 alert in 6 is real


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestDriversAndValue(unittest.TestCase):
    def test_learning_curves(self):
        r = L.learning_curves()
        self.assertEqual(r["n_total"], 1797)
        want = {"logreg": (0.207, 0.130, 0.078, 0.045, 0.033), "knn": (0.287, 0.187, 0.121, 0.053, 0.030),
                "mlp": (0.224, 0.146, 0.086, 0.039, 0.024)}
        for k, row in want.items():
            for n, v in zip((50, 100, 200, 500, 1000), row):
                self.assertAlmostEqual(r[k][n], v, delta=HALF, msg=(k, n))

    def test_compute_growth(self):
        self.assertAlmostEqual(L_raw.implied_doubling_months(300000, 60), 3.30, delta=0.0051)
        self.assertAlmostEqual(L_raw.growth_factor(24, 60), 5.66, delta=0.0051)
        self.assertEqual(L_raw.growth_factor(6, 60), 1024.0)

    def test_campaign(self):
        c = L_raw.campaign_profit()
        self.assertEqual((c["contacted"], c["model"], c["random"]), (1000.0, 17500.0, 2500.0))
        self.assertAlmostEqual(c["break_even_precision"], 0.0667, delta=0.00005)
        self.assertAlmostEqual(0.30 * 0.25 * 300, 22.5, places=12)
        self.assertAlmostEqual(0.10 * 0.25 * 300, 7.5, places=12)
        self.assertEqual(c["model"] - c["random"], 15000.0)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestBookStructure(unittest.TestCase):
    def test_structure(self):
        b = L_raw.book_structure()
        self.assertEqual((b["chapters"], b["parts"]), (62, 12))
        self.assertEqual(b["levels"], {"core": 43, "advanced": 15, "elective": 4})
        self.assertEqual(b["path_sizes"], {"core": 21, "app": 39, "ml": 38, "research": 37, "arch": 39})
        self.assertTrue(all(b["paths_closed"].values()))
        self.assertEqual(b["chain_len"], 20)
        self.assertEqual(b["chain"][0], "ai-landscape")
        self.assertEqual(b["chain"], ["ai-landscape", "python-scientific", "linear-algebra", "calculus-optimization", "probability",
                                      "statistics-information", "learning-framework", "linear-models", "neural-networks", "pytorch",
                                      "training-deep-nets", "sequence-models", "transformer", "llm-inference", "prompt-context", "rag",
                                      "agents", "ai-security", "governance", "ai-strategy"])
        self.assertEqual({k: b["per_part"][k] for k in ("classical-ai", "machine-learning", "deep-learning", "llm", "reinforcement-learning")},
                         {"classical-ai": 3, "machine-learning": 9, "deep-learning": 7, "llm": 7, "reinforcement-learning": 3})
        self.assertEqual(b["chain_by_path"], {"core": 15, "app": 20, "ml": 16, "research": 15, "arch": 20})
        self.assertEqual(sum(b["per_part"].values()), 62)
        self.assertEqual(len(b["projects"]), 10)


if __name__ == "__main__":
    unittest.main()
