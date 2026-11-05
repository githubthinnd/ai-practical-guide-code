"""Reproduce every number printed in the chapter "Model Interpretability and Uncertainty Quantification" (numpy,
scikit-learn 1.7.2, torch 2.15.0 in code/.venv)."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    import torch
    from aiguide import interpret as I_raw
    from aiguide.memo import memo_module
    I = memo_module(I_raw)                   # expensive experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/trustworthy-ai/interpretability"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy, scikit-learn and torch")
class TestGlobal(unittest.TestCase):
    def test_importance(self):
        r = I.importance_experiment()
        self.assertAlmostEqual(r["oracle_auc"], 0.674, delta=HALF)
        self.assertAlmostEqual(r["with_leak"]["auc"], 0.938, delta=HALF)
        self.assertAlmostEqual(r["without_leak"]["auc"], 0.635, delta=HALF)
        self.assertAlmostEqual(r["with_leak"]["importance"]["retention_offer"], 0.337, delta=HALF)
        want = {"tenure": (0.052, 0.656), "plan": (0.040, 0.367), "calls": (0.026, 0.407), "log_spend": (0.009, 0.0),
                "login": (0.006, 0.256), "highlands": (0.004, 0.121)}
        for k, (imp, true) in want.items():
            self.assertAlmostEqual(r["without_leak"]["importance"][k], imp, delta=HALF, msg=k)
            self.assertAlmostEqual(r["true"][k], true, delta=HALF, msg=k)
        others = [v for k, v in r["with_leak"]["importance"].items() if k != "retention_offer"]
        self.assertLess(max(others), 0.017)
        self.assertGreater(r["with_leak"]["importance"]["retention_offer"] / max(others), 20)

    def test_pdp_and_figure(self):
        r = I.pdp_experiment()
        self.assertAlmostEqual(100 * r["share_over_36"], 13.2, delta=0.051)
        pts = I.pdp_points()
        self.assertEqual(dict(pts["model"])[24], 0.075)
        self.assertEqual(dict(pts["truth"])[24], 0.138)
        self.assertEqual(dict(pts["model"])[36], 0.139)
        self.assertEqual(dict(pts["truth"])[36], 0.092)
        for k in ("model", "truth"):
            for got in figure_points(f"pdp:{k}").values():
                self.assertEqual(got, [(float(g), v) for g, v in pts[k]])

    def test_correlated(self):
        r = I.correlated_experiment()
        self.assertAlmostEqual(r["corr"], 0.995, delta=HALF)
        self.assertAlmostEqual(r["A"]["r2"], 0.887, delta=HALF)
        self.assertAlmostEqual(r["B"]["r2"], 0.883, delta=HALF)
        self.assertAlmostEqual(r["A"]["coef"][0], 0.997, delta=HALF)
        self.assertAlmostEqual(r["B"]["coef"][0], 0.985, delta=HALF)
        self.assertEqual(r["off_manifold_data"], 0.0)
        self.assertAlmostEqual(100 * r["off_manifold_permuted"], 72.5, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy, scikit-learn and torch")
class TestLocal(unittest.TestCase):
    def test_shapley_worked_example(self):
        self.assertEqual(I.shapley_example(), [3.0, 3.0])
        self.assertEqual(0.5 * (2 - 0) + 0.5 * (6 - 2), 3.0)

    def test_linear_shap(self):
        r = I.linear_shap_check()
        self.assertLess(r["max_diff"], 1e-12)
        self.assertAlmostEqual(r["sum"], r["gap"], places=12)
        want = (-0.036, 0.365, -0.538, 0.021, -0.082, 0.263)
        for got, w in zip(r["coef_logit_units"], want):
            self.assertAlmostEqual(got, w, delta=HALF)

    def test_customer(self):
        r = I.customer_explanation()
        self.assertEqual(r["x"][:4], [30.0, 2.0, 1.0, 4.0])
        want_phi = (0.199, 0.545, 0.126, -0.426, -0.364, -0.022)
        want_truth = (-0.351, 0.446, -0.125, -0.128, 0.0, -0.036)
        for got, w in zip(r["phi"], want_phi):
            self.assertAlmostEqual(got, w, delta=HALF)
        for got, w in zip(r["truth"], want_truth):
            self.assertAlmostEqual(got, w, delta=HALF)
        self.assertAlmostEqual(sum(r["phi"]), r["fx"] - r["base"], places=9)
        self.assertAlmostEqual(r["fx"] - r["base"], 0.058, delta=HALF)

    def test_lime(self):
        r = I.lime_experiment()
        self.assertAlmostEqual(r["true"][0], 0.212, delta=HALF)
        want = {0.1: (0.197, 0.093), 0.3: (0.161, 0.077), 1.0: (0.050, 0.029), 3.0: (0.011, 0.028)}
        for w, (m, sd) in want.items():
            self.assertAlmostEqual(r[w]["mean"][0], m, delta=HALF, msg=w)
            self.assertAlmostEqual(r[w]["sd"][0], sd, delta=HALF, msg=w)
            self.assertAlmostEqual(r[w]["mean"][1], 1.0, delta=0.05)

    def test_exercise_c1(self):
        f = lambda Z: 3 * Z[:, 0] + Z[:, 0] * Z[:, 1]
        self.assertTrue(np.allclose(I_raw.shapley(f, np.array([2.0, 1.0]), np.zeros((1, 2))), [7, 1]))


@unittest.skipUnless(HAVE, "needs numpy, scikit-learn and torch")
class TestNeural(unittest.TestCase):
    def test_relu_example(self):
        r = I.relu_example()
        self.assertEqual(r["grad"], 0.0)
        self.assertAlmostEqual(r["ig"], 1.0, places=6)
        self.assertEqual(r["change"], 1.0)

    def test_completeness(self):
        r = I.completeness_experiment()
        self.assertAlmostEqual(r["gap"], 0.0515, delta=0.00005)
        errs = r["errors"]
        self.assertLess(errs[5], 1e-4)
        self.assertGreater(errs[5], 1e-5)
        self.assertLess(errs[100], 1e-6)
        self.assertLess(errs[500], errs[100])

    def test_exercise_c3(self):
        f = lambda z: (z ** 2).sum(dim=-1)
        ig = I_raw.integrated_gradients(f, torch.tensor([3.0]), torch.tensor([0.0]), steps=1000)
        self.assertAlmostEqual(float(ig[0]), 9.0, places=4)
        self.assertEqual(2 * 3 * 3, 18)


@unittest.skipUnless(HAVE, "needs numpy, scikit-learn and torch")
class TestConformal(unittest.TestCase):
    def test_worked_example(self):
        s = np.array([0.3, 1.2, 0.5, 2.0, 0.8, 1.5, 0.1, 0.9, 3.0])
        self.assertEqual(math.ceil(10 * 0.8), 8)
        self.assertEqual(I_raw.conformal_quantile(s, 0.2), 2.0)
        self.assertAlmostEqual(8 / 10, 0.8)

    def test_exercise_c2(self):
        self.assertEqual(math.ceil(20 * 0.9), 18)
        self.assertEqual(math.ceil(9 * 0.9), 9)
        self.assertEqual(I_raw.conformal_quantile(np.arange(8.0), 0.1), np.inf)

    def test_experiment_and_figure(self):
        r = I.conformal_experiment()
        self.assertAlmostEqual(r["bound"], 0.902, delta=HALF)
        self.assertAlmostEqual((0.2 + 2) / 0.2, 11)
        want = {"gaussian": (0.900, 0.749, 1.000, 4.46), "conformal": (0.901, 0.752, 1.000, 4.50),
                "cqr": (0.901, 0.900, 0.911, 4.03)}
        for k, (cov, hi, lo, width) in want.items():
            self.assertAlmostEqual(r[k]["cov"], cov, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["hi"], hi, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["lo"], lo, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["width"], width, delta=0.0051, msg=k)
        self.assertGreaterEqual(r["conformal"]["cov"], 0.9)
        self.assertLessEqual(r["conformal"]["cov"], r["bound"])
        self.assertAlmostEqual(r["min_cov_conformal"], 0.845, delta=HALF)
        pts = I.coverage_bins()
        for k in ("conformal", "cqr"):
            for got in figure_points(f"cov:{k}").values():
                self.assertEqual(got, pts[k])


if __name__ == "__main__":
    unittest.main()
