"""Reproduce every number printed in the chapter "Data Engineering for AI" (numpy, scikit-learn 1.7.2 in code/.venv;
zlib and hashlib from the standard library)."""
import math
import re
import unittest
import zlib
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import dataeng as D_raw
    from aiguide.memo import memo_module
    D = memo_module(D_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/ai-engineering/data-engineering"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestStorage(unittest.TestCase):
    def test_worked_example(self):
        self.assertEqual(10 ** 6 * 20 * 8, 160_000_000)
        self.assertEqual(10 ** 6 * 2 * 8, 16_000_000)
        self.assertAlmostEqual(10 ** 6 * 8 / 12 / 1e6, 0.67, delta=0.005)
        self.assertAlmostEqual(160 / (8 / 12), 240)

    def test_experiment(self):
        r = D.storage_experiment()
        self.assertEqual((r["row"], r["column"], r["march_rows"], r["partition"]), (32_000_000, 3_200_000, 16980, 135840))
        self.assertAlmostEqual(r["row"] / r["partition"], 235.6, delta=0.05)
        self.assertEqual(zlib.ZLIB_VERSION.split(".")[0], "1")
        want = {"cont": 1.04, "code": 15.07, "day": 494.74, "spend": 1.06}
        for k, v in want.items():
            self.assertAlmostEqual(r["ratio"][k], v, delta=0.0051, msg=k)

    def test_exercise_c1(self):
        self.assertEqual(5 * 10 ** 6 * 30 * 8, 1_200_000_000)
        self.assertEqual(5 * 10 ** 6 * 3 * 8, 120_000_000)
        self.assertAlmostEqual(120 / 52, 2.31, delta=0.005)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestStreaming(unittest.TestCase):
    def test_worked_example(self):
        ev = [(5, 8), (50, 55), (70, 75), (55, 90), (130, 131), (62, 140), (40, 150)]
        emitted, dropped = D_raw.window_counts(ev, 60, 20)
        self.assertEqual(emitted, {0: (3, 131)})
        self.assertEqual(dropped, 1)
        self.assertEqual(D_raw.window_counts(ev, 60, 100), ({}, 0))           # exercise C2: nothing closes, nothing dropped

    def test_experiment_and_figure(self):
        r = D.streaming_experiment()
        self.assertEqual((r["n_events"], r["deliveries"]), (6000, 6108))
        self.assertAlmostEqual(100 * r["dup_share"], 1.8, delta=0.0051)
        want = [(0, 16.25, 3.4), (10, 8.73, 13.8), (30, 5.20, 33.3), (120, 3.00, 123.4), (300, 0.0, 303.4)]
        for (w, drop, exact, lat), (w2, d2, l2) in zip(r["rows"], want):
            self.assertEqual(w, w2)
            self.assertAlmostEqual(100 * drop, d2, delta=0.0051)
            self.assertAlmostEqual(lat, l2, delta=0.051)
        self.assertEqual([round(x[2], 3) for x in r["rows"]], [0.0, 0.0, 0.0, 0.056, 1.0])
        pts = D.watermark_curve()
        for got in figure_points("watermark").values():
            self.assertEqual(got, pts)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestQuality(unittest.TestCase):
    def test_contract(self):
        r = D.contract_experiment()
        self.assertEqual(r, {"clean": [], "unit_change": ["range:tenure_months"], "null_spike": ["nulls:days_since_login"],
                             "duplicates": ["unique:customer_id"], "new_category": ["values:plan"],
                             "renamed_column": ["schema"]})

    def test_unit_change(self):
        r = D.unit_change_impact()
        self.assertAlmostEqual(r["churn_rate"], 0.19)
        self.assertAlmostEqual(r["clean"]["auc"], 0.693, delta=HALF)
        self.assertAlmostEqual(r["unit_change"]["auc"], 0.623, delta=HALF)
        self.assertAlmostEqual(r["clean"]["mean_p"], 0.182, delta=HALF)
        self.assertAlmostEqual(r["unit_change"]["mean_p"], 0.010, delta=HALF)
        self.assertAlmostEqual(100 * r["clean"]["flagged"], 12.2, delta=0.051)
        self.assertEqual(r["unit_change"]["flagged"], 0.0)
        self.assertAlmostEqual(r["coef_tenure"], -0.036, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestLabels(unittest.TestCase):
    def test_majority_formula(self):
        p1, p2, p3 = 0.95, 0.80, 0.60
        self.assertAlmostEqual(p1 * p2 + p1 * p3 + p2 * p3, 1.81)
        self.assertAlmostEqual(2 * p1 * p2 * p3, 0.912)
        self.assertAlmostEqual(1.81 - 0.912, 0.898)
        odds = lambda p: p / (1 - p)
        self.assertAlmostEqual(odds(p2), 4); self.assertAlmostEqual(odds(p3), 1.5)
        self.assertAlmostEqual(odds(p2) * odds(p3), 6); self.assertAlmostEqual(odds(p1), 19)
        # majority beats the best annotator iff odds(p2) * odds(p3) > odds(p1)
        maj = lambda a, b, c: a * b + a * c + b * c - 2 * a * b * c
        for a, b, c in ((0.95, 0.80, 0.60), (0.7, 0.68, 0.66), (0.9, 0.6, 0.55), (0.8, 0.75, 0.75)):
            self.assertEqual(maj(a, b, c) > a, odds(b) * odds(c) > odds(a), (a, b, c))
        self.assertAlmostEqual(3 * 0.81 - 2 * 0.729, 0.972)                      # exercise C3
        self.assertAlmostEqual(0.54 + 0.54 + 0.36 - 2 * 0.324, 0.792)

    def test_experiment(self):
        r = D.labeling_experiment()
        for got, want in zip(r["annotators"], (0.952, 0.787, 0.601)):
            self.assertAlmostEqual(got, want, delta=HALF)
        self.assertAlmostEqual(r["majority"], 0.895, delta=HALF)
        self.assertAlmostEqual(r["dawid_skene"], 0.952, delta=HALF)
        for got, want in zip(r["estimated_acc"], (0.925, 0.802, 0.605)):
            self.assertAlmostEqual(got, want, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestVersioning(unittest.TestCase):
    def test_fingerprint(self):
        a, b, c = D_raw.fingerprint_example()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual((a[:8], c[:8]), ("5b364737", "2f617b0d"))

    def test_snapshots(self):
        r = D.snapshot_experiment()
        self.assertEqual(r["full"], 3_000_000)
        want = [(10, 128_920, 0.010), (100, 376_600, 0.095), (1000, 1_939_000, 0.632)]
        for (k, stored, p), (k2, s2, p2) in zip(r["rows"], want):
            self.assertEqual((k, stored), (k2, s2))
            self.assertAlmostEqual(p, p2, delta=HALF)
        # n + (days - 1) n p, the expected storage when every changed chunk is new content
        self.assertAlmostEqual(100_000 + 29 * 100_000 * (1 - 0.999 ** 100), 376_100, delta=100)
        self.assertAlmostEqual(3_000_000 / 128_920, 23.3, delta=0.05)

    def test_overlap(self):
        r = D.overlap_experiment()
        self.assertEqual((r["found"], r["split_pairs"], r["test_size"]), (52, 52, 1546))
        self.assertAlmostEqual(r["expected"], 63.0)

    def test_as_of_example(self):
        self.assertEqual(D_raw.as_of([3, 10, 25], [1, 2, 3], 20), 2)
        self.assertIsNone(D_raw.as_of([3, 10, 25], [1, 2, 3], 2))


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestFeatureStoreAndSynthetic(unittest.TestCase):
    def test_point_in_time(self):
        r = D.point_in_time_experiment()
        self.assertAlmostEqual(r["churn_rate"], 0.112, delta=HALF)
        self.assertAlmostEqual(r["auc_pit"], 0.636, delta=HALF)
        self.assertAlmostEqual(r["auc_naive"], 0.958, delta=HALF)
        self.assertAlmostEqual(r["offline_naive"], 0.962, delta=HALF)
        self.assertAlmostEqual(r["online_naive_model"], 0.637, delta=HALF)
        self.assertAlmostEqual(r["online_naive_mean_p"], 0.048, delta=HALF)
        self.assertAlmostEqual(r["online_pit_mean_p"], 0.119, delta=HALF)

    def test_synthetic(self):
        r = D.synthetic_experiment()
        self.assertAlmostEqual(r["real"]["auc"], 0.688, delta=HALF)
        self.assertAlmostEqual(r["copy"]["auc"], 0.688, delta=HALF)
        self.assertAlmostEqual(r["gaussian"]["auc"], 0.679, delta=HALF)
        self.assertAlmostEqual(r["holdout_dcr"], 0.221, delta=HALF)
        self.assertAlmostEqual(r["copy"]["dcr"], 0.020, delta=HALF)
        self.assertAlmostEqual(r["gaussian"]["dcr"], 0.676, delta=HALF)
        self.assertAlmostEqual(r["holdout_dcr"] / r["copy"]["dcr"], 10.8, delta=0.05)


if __name__ == "__main__":
    unittest.main()
