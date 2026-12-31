"""Reproduce every number printed in the chapter "Python for Scientific Computing and Reproducible
Experiments", and check the P01 data generator."""
import decimal
import math
import re
import sys
import unittest
from pathlib import Path

from aiguide import datasets as ds
from aiguide import scientific as sc

# Measures wall-clock time: tools/run_tests.py runs this module alone, never next to other tests.
EXCLUSIVE = True


class TestReproducibility(unittest.TestCase):
    def test_fingerprint(self):
        rows = ds.p01_churn()
        self.assertEqual(sc.fingerprint(rows)[:16], "0e26dacf55261224")
        changed = [dict(r) for r in rows]
        changed[0]["monthly_spend"] += 0.01
        self.assertEqual(sc.fingerprint(changed)[:16], "9e290ec575a1e238")
        self.assertEqual(sc.fingerprint(ds.p01_churn()), sc.fingerprint(rows))      # same seed, same data

    def test_notebook_order(self):
        self.assertEqual(sc.run_cells([1, 2, 3]), {"x": 10, "y": 2})
        self.assertEqual(sc.run_cells([1, 3, 2]), {"x": 10, "y": 11})


class TestFloatingPoint(unittest.TestCase):
    def test_representation(self):
        self.assertNotEqual(0.1 + 0.2, 0.3)
        self.assertEqual(repr(0.1 + 0.2), "0.30000000000000004")
        self.assertTrue(str(decimal.Decimal(0.1)).startswith("0.1000000000000000055511151231257827"))
        self.assertEqual(sys.float_info.epsilon, 2 ** -52)
        self.assertAlmostEqual(sys.float_info.epsilon, 2.22e-16, delta=0.005e-16)
        self.assertAlmostEqual(sys.float_info.max / 1e308, 1.80, delta=0.005)

    def test_formats(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed; run `make venv`")
        self.assertAlmostEqual(float(np.finfo(np.float32).eps), 1.19e-7, delta=0.005e-7)
        self.assertAlmostEqual(float(np.finfo(np.float32).max), 3.40e38, delta=0.005e38)
        self.assertEqual(float(np.finfo(np.float16).eps), 2 ** -10)
        self.assertAlmostEqual(2 ** -10, 9.77e-4, delta=0.005e-4)
        self.assertEqual(float(np.finfo(np.float16).max), 65504)
        self.assertEqual(2 ** -7, 0.0078125)                                    # bfloat16 epsilon
        with np.errstate(over="ignore"):
            self.assertTrue(np.isinf(np.float16(65504) + np.float16(16)))
        self.assertEqual(float(np.float32(16777216) + np.float32(1)), 16777216)  # 2^24 + 1 is lost
        self.assertEqual(2 ** 24, 16777216)

    def test_overflow_underflow_cancellation(self):
        with self.assertRaises(OverflowError):
            math.exp(710)
        self.assertEqual(math.exp(-746), 0.0)
        self.assertEqual(math.exp(-745), 5e-324)
        diff = (1 + 1e-15) - 1
        self.assertAlmostEqual(diff, 1.1102e-15, delta=0.00005e-15)
        self.assertAlmostEqual((diff - 1e-15) / 1e-15, 0.11, places=2)

    def test_variance_cancellation(self):
        shifted = [1e9 + v for v in (4, 7, 13, 16)]
        self.assertEqual(sc.naive_variance(shifted), 0.0)
        self.assertEqual(sc.two_pass_variance(shifted), 22.5)
        self.assertEqual(sc.two_pass_variance([4, 7, 13, 16]), 22.5)
        # Deviations from the mean 10 are -6, -3, 3, 6.
        self.assertEqual((36 + 9 + 9 + 36) / 4, 22.5)
        self.assertEqual((1e9 + 16) ** 2 > 1e18, True)

    def test_logsumexp(self):
        x = [1000, 1001, 1002]
        self.assertTrue(all(math.isnan(v) for v in sc.softmax_naive(x)))
        p = sc.softmax(x)
        for got, want in zip(p, [0.090031, 0.244728, 0.665241]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertEqual(p, sc.softmax([0, 1, 2]))
        self.assertAlmostEqual(sc.logsumexp(x), 1002.407606, places=6)
        self.assertAlmostEqual(math.log(math.exp(-2) + math.exp(-1) + 1), 0.407606, places=6)
        self.assertAlmostEqual(math.exp(-2), 0.135335, places=6)
        self.assertAlmostEqual(math.exp(-1), 0.367879, places=6)
        self.assertAlmostEqual(1 + math.exp(-2) + math.exp(-1), 1.503215, places=6)


class TestNumpy(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed; run `make venv`")
        self.np = np

    def test_memory_model(self):
        np = self.np
        a = np.zeros((3, 4))
        self.assertEqual(a.strides, (32, 8))
        self.assertEqual(a.T.strides, (8, 32))
        self.assertEqual(a.nbytes, 96)
        self.assertEqual(a.astype(np.float32).nbytes, 48)
        self.assertTrue(np.shares_memory(a, a.T))
        self.assertTrue(np.shares_memory(a, a[:, 1]))
        self.assertFalse(np.shares_memory(a, a[:, [1, 2]]))
        self.assertEqual(a[:, 1].strides, (32,))

    def test_broadcasting(self):
        np = self.np
        col = np.array([[0], [10], [20]])
        row = np.array([[1, 2, 3, 4]])
        self.assertEqual((col + row).shape, (3, 4))
        self.assertEqual((col + row)[2].tolist(), [21, 22, 23, 24])
        x = np.array([[1.0, 100.0], [3.0, 300.0]])
        self.assertEqual((x - x.mean(axis=0)).tolist(), [[-1, -100], [1, 100]])
        with self.assertRaises(ValueError):
            np.zeros((3, 4)) + np.zeros(3)

    def test_vectorization_speed(self):
        loop, vec = sc.time_sum_of_squares()
        self.assertGreater(loop / vec, 20)          # about 100x on the authors' machine


class TestPandas(unittest.TestCase):
    def setUp(self):
        try:
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest("pandas not installed; run `make venv`")
        self.df = ds.to_dataframe(ds.p01_churn())

    def test_p01_shape_and_rates(self):
        df = self.df
        self.assertEqual(df.shape, (5000, 9))
        self.assertAlmostEqual(df.churn.mean(), 0.18)
        self.assertEqual(int(df.days_since_login.isna().sum()), 232)
        rates = df.groupby("plan", observed=True).churn.mean().round(4).to_dict()
        self.assertEqual(rates, {"basic": 0.2253, "standard": 0.1596, "premium": 0.0826})
        rates = df.groupby("region", observed=True).churn.mean().round(4).to_dict()
        self.assertEqual(rates["highlands"], 0.2099)
        self.assertEqual(rates["south"], 0.1671)

    def test_leaky_column(self):
        import pandas as pd
        tab = pd.crosstab(self.df.retention_offer, self.df.churn)
        self.assertEqual(tab.loc[1, 1], 767)
        self.assertEqual(tab.loc[0, 1], 133)
        self.assertEqual(tab.loc[1, 0], 136)
        self.assertEqual(tab.loc[0, 0], 3964)
        self.assertAlmostEqual(767 / (767 + 136), 0.849391, places=6)
        self.assertAlmostEqual(767 / 900, 0.852222, places=6)

    def test_missing_values(self):
        df = self.df
        self.assertAlmostEqual(float(df.days_since_login.mean()), 6.571, places=3)
        self.assertAlmostEqual(float(df.days_since_login.fillna(0).mean()), 6.266, places=3)
        self.assertTrue(math.isnan(float("nan")) and float("nan") != float("nan"))

    def test_category_memory(self):
        import pandas as pd
        obj = pd.DataFrame(ds.p01_churn()).region.memory_usage(deep=True)
        cat = self.df.region.memory_usage(deep=True)
        self.assertGreater(obj / cat, 40)
        self.assertAlmostEqual(obj / 1000, 270, delta=15)
        self.assertAlmostEqual(cat / 1000, 5, delta=1)

    def test_join_explosion(self):
        import pandas as pd
        customers = pd.DataFrame({"customer_id": ["A", "B"], "region": ["north", "south"]})
        orders = pd.DataFrame({"customer_id": ["A", "A", "B"], "amount": [100, 50, 70]})
        joined = orders.merge(customers, on="customer_id", how="left", validate="m:1")
        self.assertEqual(len(joined), 3)
        self.assertEqual(joined.groupby("region").amount.sum().to_dict(), {"north": 150, "south": 70})
        dup = pd.concat([customers, customers.iloc[[0]]])          # customer A entered twice
        with self.assertRaises(pd.errors.MergeError):
            orders.merge(dup, on="customer_id", how="left", validate="m:1")
        self.assertEqual(len(orders.merge(dup, on="customer_id", how="left")), 5)
        self.assertEqual(orders.merge(dup, on="customer_id").amount.sum(), 370)


class TestVisualization(unittest.TestCase):
    def test_anscombe(self):
        for name, (xs, ys) in sc.ANSCOMBE.items():
            s = sc.summary(xs, ys)
            self.assertEqual(s["mean_x"], 9.0, name)
            self.assertAlmostEqual(s["var_x"], 11.0, places=9)
            self.assertAlmostEqual(s["mean_y"], 7.50, places=2)
            self.assertAlmostEqual(s["var_y"], 4.12, delta=0.01)
            self.assertAlmostEqual(s["corr"], 0.816, delta=0.001)
            self.assertAlmostEqual(s["slope"], 0.500, places=3)
            self.assertAlmostEqual(s["intercept"], 3.00, places=2)

    def test_figure_points_match_data(self):
        chapter = Path(__file__).resolve().parents[2] / "book/parts/foundations/python-scientific"
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for name, (xs, ys) in sc.ANSCOMBE.items():
                block = re.search(r"%% anscombe:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: set {name} not found")
                pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual(pts, list(zip(map(float, xs), ys)))


class TestDeterminism(unittest.TestCase):
    def test_order_of_addition(self):
        self.assertEqual(sc.add_left_to_right([1e16, 1.0, -1e16]), 0.0)
        self.assertEqual(sc.add_left_to_right([1e16, -1e16, 1.0]), 1.0)
        self.assertEqual(math.fsum([1e16, 1.0, -1e16]), 1.0)
        self.assertEqual(1e16 + 1.0, 1e16)
        self.assertEqual(math.ulp(1e16), 2.0)

    def test_seeds(self):
        import random
        a = random.Random(42)
        b = random.Random(42)
        self.assertEqual([a.random() for _ in range(3)], [b.random() for _ in range(3)])
        self.assertAlmostEqual(random.Random(42).random(), 0.639427, places=6)

    def test_tolerances(self):
        self.assertTrue(math.isclose(0.1 + 0.2, 0.3))
        self.assertFalse(math.isclose(1e-17, 0.0))
        self.assertTrue(math.isclose(1e-17, 0.0, abs_tol=1e-12))
        self.assertAlmostEqual(abs((0.1 + 0.2) - 0.3), 5.55e-17, delta=0.005e-17)
