"""Reproduce every number printed in the chapter "MLOps: Automating the Model Life Cycle" (numpy, scikit-learn 1.7.2 in
code/.venv). Durations, sizes and failure rates are illustrative assumptions stated in the chapter."""
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import mlops as M_raw
    from aiguide.memo import memo_module
    M = memo_module(M_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/ai-engineering/mlops"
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
class TestListings(unittest.TestCase):
    def test_run_id(self):
        rec = {"data": "1df7", "code": "a1b2", "params": {"C": 1.0}, "seed": 0, "env": {"sklearn": "1.7.2"}}
        self.assertEqual(M_raw.run_id(rec), "ffb413276d9c")
        self.assertEqual(M_raw.run_id(dict(reversed(list(rec.items())))), "ffb413276d9c")   # key order is irrelevant
        self.assertEqual(M_raw.run_id({**rec, "seed": 1}), "acd0380c22c1")

    def test_promote(self):
        gates = [lambda c, h: (c["auc"] >= h["auc"] - 0.01, "auc"), lambda c, h: (abs(c["gap"]) <= 0.02, "calibration")]
        self.assertEqual(M_raw.promote({"auc": 0.689, "gap": 0.274}, {"auc": 0.690, "gap": 0.0}, gates),
                         (False, ["calibration"]))
        self.assertEqual(M_raw.promote({"auc": 0.69, "gap": 0.01}, {"auc": 0.69, "gap": 0.0}, gates), (True, []))

    def test_ml_test_score_example(self):
        sections = {"data": 3.5, "model": 2.0, "infrastructure": 4.0, "monitoring": 1.0}
        self.assertEqual(min(sections.values()), 1.0)
        self.assertEqual(sum(sections.values()), 10.5)

    def test_retry_worked_example(self):
        t, q = [20, 30, 60], 0.1
        self.assertAlmostEqual(M_raw.expected_time(t, q, True), 122.2, delta=0.051)
        self.assertAlmostEqual(110 / 0.9, 122.2, delta=0.051)
        self.assertAlmostEqual(20 + 30 * 0.9 + 60 * 0.81, 95.6, delta=1e-9)
        self.assertAlmostEqual(0.9 ** 3, 0.729)
        self.assertAlmostEqual(M_raw.expected_time(t, q, False), 131.1, delta=0.051)
        self.assertAlmostEqual(95.6 / 0.729, 131.1, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestSelection(unittest.TestCase):
    def test_true_auc_matches_label_draws(self):
        F, X, y, p = M_raw._p01()
        self.assertAlmostEqual(M_raw.true_auc(p, p), 0.712, delta=HALF)
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(1)
        draws = np.mean([roc_auc_score(rng.random(len(p)) < p, p) for _ in range(200)])
        self.assertAlmostEqual(draws, M_raw.true_auc(p, p), delta=0.002)

    def test_winners_curse(self):
        r = M.selection_experiment()
        self.assertAlmostEqual(r["ceiling"], 0.712, delta=HALF)
        self.assertAlmostEqual(r["true_range"][0], 0.561, delta=HALF)
        self.assertAlmostEqual(r["true_range"][1], 0.703, delta=HALF)
        want = {1: (0.654, 0.654, 0.654, 0.654), 2: (0.679, 0.679, 0.679, 0.680), 5: (0.697, 0.695, 0.696, 0.698),
                10: (0.702, 0.698, 0.699, 0.703), 20: (0.703, 0.696, 0.697, 0.703), 50: (0.705, 0.694, 0.694, 0.703)}
        for k, (val, true, test, best) in want.items():
            for key, w in zip(("val", "true", "test", "best_true"), (val, true, test, best)):
                self.assertAlmostEqual(r[k][key], w, delta=HALF, msg=(k, key))
        self.assertAlmostEqual(r[50]["val"] - r[50]["true"], 0.011, delta=HALF)       # optimism of the winner
        self.assertAlmostEqual(r[50]["best_true"] - r[50]["true"], 0.010, delta=HALF)  # regret
        self.assertAlmostEqual(r[10]["val"] - r[10]["true"], 0.004, delta=HALF)
        gaps = [round(round(r[k]["val"], 3) - round(r[k]["true"], 3), 3) for k in (1, 2, 5, 10, 20, 50)]
        self.assertEqual(gaps, [0.0, 0.0, 0.002, 0.004, 0.007, 0.011])                # last column of the table
        pts = M.selection_points()
        for got in figure_points("sel:val").values():
            self.assertEqual(got, [(float(k), v) for k, v in pts["val"]])
        for got in figure_points("sel:true").values():
            self.assertEqual(got, [(float(k), v) for k, v in pts["true"]])


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestBugs(unittest.TestCase):
    def test_bug_matrix(self):
        r = M.bug_experiment()
        self.assertEqual(r["slices"], {"highlands": 152, "missing_login": 60})
        self.assertAlmostEqual(r["observed_rate"], 0.182, delta=HALF)
        self.assertAlmostEqual(r["ref"]["tol"]["highlands"], 0.097, delta=HALF)
        self.assertAlmostEqual(r["ref"]["tol"]["missing_login"], 0.155, delta=HALF)
        want = {  # auc, mean score, (auc, calib, slice, directional, consistency), serving true AUC, serving profit
            "ref": (0.690, 0.181, (1, 1, 1, 1, 1), 0.712, 74191),
            "calib": (0.689, 0.456, (1, 0, 0, 1, 1), 0.711, 57163),
            "clip": (0.660, 0.181, (0, 1, 1, 0, 1), 0.697, 72985),
            "region": (0.690, 0.181, (1, 1, 1, 1, 1), 0.709, 73834),
            "swap": (0.690, 0.181, (1, 1, 1, 1, 0), 0.385, 49883),
            "fill": (0.690, 0.181, (1, 1, 1, 1, 0), 0.707, 73388)}
        for k, (auc, mean, tests, sauc, profit) in want.items():
            v = r[k]
            self.assertAlmostEqual(v["auc"], auc, delta=HALF, msg=k)
            self.assertAlmostEqual(v["mean"], mean, delta=HALF, msg=k)
            self.assertEqual(tuple(int(v["tests"][t]) for t in ("auc", "calib", "slice", "directional", "consistency")),
                             tests, msg=k)
            self.assertAlmostEqual(v["serve_true_auc"], sauc, delta=HALF, msg=k)
            self.assertAlmostEqual(v["serve_profit"], profit, delta=0.51, msg=k)
        self.assertAlmostEqual(r["region"]["true_gap_highlands"], -0.059, delta=HALF)
        self.assertAlmostEqual(r["ref"]["true_gap_highlands"], -0.020, delta=HALF)
        self.assertAlmostEqual(r["calib"]["gaps"]["highlands"], 0.327, delta=HALF)
        self.assertAlmostEqual(r["region"]["gaps"]["highlands"], 0.022, delta=HALF)
        self.assertEqual(round(r["ref"]["serve_profit"]) - round(r["swap"]["serve_profit"]), 24308)
        # sample size a slice needs to see a 0.06 gap at three standard errors, at the slice's own observed churn rate
        rate = r["slice_rates"]["highlands"]
        self.assertAlmostEqual(rate, 0.20, delta=0.005)                       # printed as about 0.20
        self.assertAlmostEqual(3 * (rate * (1 - rate) / 152) ** 0.5, 0.097, delta=HALF)   # the threshold printed above
        self.assertAlmostEqual(M.slice_sample_size(0.20, 0.06), 400, delta=1e-9)
        self.assertAlmostEqual(9 * 0.20 * 0.80 / 0.06 ** 2, 400, delta=1e-9)
        self.assertAlmostEqual(400 / 152, 2.6, delta=0.05)
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            self.assertIn("= 400$", text)
            self.assertNotIn("504", text)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestContinuousTraining(unittest.TestCase):
    def test_policies(self):
        r = M.ct_summary()
        self.assertAlmostEqual(r["rate_first"], 0.184, delta=HALF)
        self.assertAlmostEqual(r["rate_last"], 0.267, delta=HALF)
        self.assertAlmostEqual(r["oracle_total"], 1722593, delta=0.51)
        want = {"static": (51457, 1.0, 2.99), "manual": (26037, 4.0, 1.51), "monthly": (12364, 24.0, 0.72),
                "gated": (8606, 24.0, 0.50), "triggered": (16055, 3.5, 0.93)}
        for k, (short, fits, pct) in want.items():
            self.assertAlmostEqual(r[k]["short"], short, delta=0.51, msg=k)
            self.assertAlmostEqual(r[k]["fits"], fits, delta=0.051, msg=k)
            self.assertAlmostEqual(100 * r[k]["short"] / r["oracle_total"], pct, delta=0.0051, msg=k)
        effect = [round(g - m) for g, m in zip(r["gated"]["monthly"], r["monthly"]["monthly"])]
        self.assertEqual(effect[14:16], [0, 0])
        self.assertEqual(effect[16:19], [1249, 1331, 1236])
        self.assertEqual(round(r["monthly"]["short"]) - round(r["gated"]["short"]), 3758)
        self.assertGreater(r["static"]["short"] / r["gated"]["short"], 5.9)          # "almost six times"
        self.assertLess(r["static"]["short"] / r["gated"]["short"], 6)
        self.assertEqual([round(o - g) for o, g in zip(r["oracle"], r["gated"]["monthly"])][16:19], [507, 488, 302])
        # the gate drops the broken month and keeps the healthy one after it, in every run
        for s in range(20):
            rates = {t: float(M.drift_month(t, seed=s, broken=(14,))[1].mean()) for t in range(-6, 24)}
            passed = M_raw.gate_passes(rates)
            self.assertNotIn(14, passed)
            self.assertIn(15, passed)
            self.assertGreater(abs(rates[15] - rates[14]), 0.05)      # a previous-month gate would drop month 15
        pts = M.ct_points()
        for pol in ("static", "manual", "gated"):
            for got in figure_points(f"ct:{pol}").values():
                self.assertEqual(got, [(float(t), float(v)) for t, v in pts[pol]], msg=pol)


@unittest.skipUnless(HAVE, "needs numpy")
class TestPackagingAndPipelines(unittest.TestCase):
    def test_layers(self):
        good, bad, best = ["base", "deps", "code", "model"], ["base", "code", "deps", "model"], ["base", "deps", "model", "code"]
        self.assertEqual([M_raw.rebuild_mb(o, ["code"]) for o in (good, bad, best)], [45, 945, 5])
        self.assertEqual([M_raw.rebuild_month(o) for o in (good, bad, best)], [2905, 38900, 1325])
        self.assertEqual(40 * 945 + 4 * 40 + 940, 38900)
        self.assertEqual(40 * 45 + 4 * 40 + 945, 2905)
        self.assertEqual(40 * 5 + 4 * 45 + 945, 1325)
        self.assertAlmostEqual(38900 / 1325, 29.4, delta=0.051)                         # "almost 30 times"

    def test_pipeline(self):
        r = M_raw.pipeline_example()
        self.assertEqual((r["serial"], r["critical"]), (151, 136))
        self.assertEqual(r["rerun"], ["train", "evaluate", "slices", "calibration", "register"])
        self.assertEqual((r["rerun_serial"], r["rerun_critical"]), (86, 81))
        self.assertEqual(20 + 5 + 30 + 60 + 10 + 10 + 1, 136)
        t = [M_raw.TIME[s] for s in M_raw.STEPS]
        for q, step, whole in ((0.05, 158.9, 207.3), (0.2, 188.8, 634.3)):
            self.assertAlmostEqual(M_raw.expected_time(t, q, True), step, delta=0.051)
            self.assertAlmostEqual(M_raw.expected_time(t, q, False), whole, delta=0.051)
        sims = [round(M.retry_sim(t, q, s), 1) for q in (0.05, 0.2) for s in (True, False)]
        self.assertEqual(sims, [158.9, 207.2, 188.7, 635.1])                            # simulation columns of the table
        self.assertGreater(M_raw.expected_time(t, 0.2, False) / M_raw.expected_time(t, 0.2, True), 3)   # "more than three times"


if __name__ == "__main__":
    unittest.main()
