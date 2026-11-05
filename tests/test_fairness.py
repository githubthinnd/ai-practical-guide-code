"""Reproduce every number printed in the chapter "Fairness and AI Ethics" (numpy, scikit-learn 1.7.2 in code/.venv)."""
import re
import unittest
from fractions import Fraction
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import fairness as F_raw
    from aiguide.memo import memo_module
    F = memo_module(F_raw)                   # cached experiments, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/trustworthy-ai/fairness-ethics"
HALF = 0.00051          # half a unit in the third decimal, plus float slack
HALF4 = 0.000051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


def cells(n_pos, n_neg, approved_pos, approved_neg, group):
    y = [1] * n_pos + [0] * n_neg
    a = [1] * approved_pos + [0] * (n_pos - approved_pos) + [1] * approved_neg + [0] * (n_neg - approved_neg)
    return y, a, [group] * (n_pos + n_neg)


def two_groups(a_cells, b_cells):
    ya, aa, ga = cells(*a_cells, 0)
    yb, ab, gb = cells(*b_cells, 1)
    return np.array(ya + yb), np.array(aa + ab), np.array(ga + gb)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestWorkedExamples(unittest.TestCase):
    def test_rates(self):
        y, a, g = two_groups((60, 40, 40, 5), (20, 30, 12, 3))
        r = F.group_rates(y, a, g)
        self.assertAlmostEqual(r[0]["selection"], 0.45)
        self.assertAlmostEqual(r[1]["selection"], 0.3)
        self.assertAlmostEqual(r[0]["tpr"], 0.666667, places=6)
        self.assertAlmostEqual(r[1]["tpr"], 0.6)
        self.assertAlmostEqual(r[0]["fpr"], 0.125)
        self.assertAlmostEqual(r[1]["fpr"], 0.1)
        self.assertAlmostEqual(r[0]["ppv"], 0.888889, places=6)
        self.assertAlmostEqual(r[1]["ppv"], 0.8)
        self.assertAlmostEqual(r[0]["selection"] - r[1]["selection"], 0.15)
        self.assertAlmostEqual(r[0]["tpr"] - r[1]["tpr"], 0.066667, places=6)
        self.assertAlmostEqual(r[0]["fpr"] - r[1]["fpr"], 0.025)

    def test_identity(self):
        self.assertAlmostEqual(F.fpr_from(0.6, 40 / 45, 40 / 60), 0.125)
        self.assertAlmostEqual(F.fpr_from(0.4, 0.8, 0.6), 0.1)
        self.assertAlmostEqual(F.fpr_from(0.4, 40 / 45, 40 / 60), 0.0556, delta=HALF4)
        # printed steps with the rounded numbers
        self.assertAlmostEqual(0.111111 / 0.888889, 0.125, places=6)
        self.assertAlmostEqual(1.5 * 0.125 * 0.666667, 0.125, places=6)
        self.assertAlmostEqual(0.666667 * 0.25 * 0.6, 0.1, places=6)
        self.assertAlmostEqual(0.666667 * 0.125 * 0.666667, 0.0556, delta=HALF4)

    def test_reweigh(self):
        y, _, g = two_groups((60, 40, 0, 0), (20, 30, 0, 0))
        w = F.reweigh(y, g)
        expect = {(0, 1): Fraction(8, 9), (0, 0): Fraction(7, 6), (1, 1): Fraction(4, 3), (1, 0): Fraction(7, 9)}
        for (k, c), v in expect.items():
            self.assertAlmostEqual(w[(g == k) & (y == c)][0], float(v))
        for k in (0, 1):
            m = g == k
            self.assertAlmostEqual((w[m] * y[m]).sum() / w[m].sum(), 8 / 15)
        self.assertAlmostEqual((80 / 3) / (80 / 3 + 70 / 3), 0.533333, places=6)

    def test_threshold_for(self):
        s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        self.assertEqual(F.threshold_for(s, 0.4), 0.8)
        self.assertEqual(F.threshold_for(s, 0.4, s > 0.55), 0.8)

    def test_emissions(self):
        it, e, co2 = F.training_emissions(8, 0.4, 72, 1.58, 0.5)
        self.assertAlmostEqual(it, 230.4)
        self.assertAlmostEqual(e, 364.032)
        self.assertAlmostEqual(co2, 182.016)
        _, _, low = F.training_emissions(8, 0.4, 72, 1.1, 0.05)
        self.assertAlmostEqual(low, 12.672)
        self.assertAlmostEqual(co2 / low, 14.364, delta=HALF)

    def test_exercise_c1(self):
        y, a, g = two_groups((50, 30, 36, 4), (20, 20, 9, 3))
        r = F.group_rates(y, a, g)
        for k, prev in ((0, 50 / 80), (1, 20 / 40)):
            self.assertAlmostEqual(F.fpr_from(prev, r[k]["ppv"], r[k]["tpr"]), r[k]["fpr"])


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestBiasSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = F.bias_sources_experiment()

    def test_data(self):
        r = self.r
        self.assertAlmostEqual(r["share_b"], 0.248, delta=HALF)
        self.assertAlmostEqual(r["base_true_0"], 0.663, delta=HALF)
        self.assertAlmostEqual(r["base_true_1"], 0.487, delta=HALF)
        self.assertAlmostEqual(r["base_recorded_1"], 0.410, delta=HALF)
        self.assertEqual(r["base_true_0"], r["base_recorded_0"])
        self.assertAlmostEqual(r["proxy_auc"], 0.882, delta=HALF)
        self.assertAlmostEqual(sum(F.DISTRICTS_B[4:]), 0.85)
        self.assertAlmostEqual(sum(F.DISTRICTS_A[4:]), 0.10)
        self.assertAlmostEqual(F.BAYES_THRESHOLD, 0.8)

    def test_table(self):
        expect = {  # selection A, B; TPR A, B; mean score B; profit
            "bayes": (0.416, 0.207, 0.574, 0.376, 0.494, 0.2008),
            "true_label": (0.423, 0.210, 0.583, 0.381, 0.496, 0.2005),
            "with_group": (0.407, 0.124, 0.563, 0.237, 0.420, 0.1963),
            "unaware": (0.394, 0.152, 0.548, 0.284, 0.448, 0.1971),
            "no_proxy": (0.381, 0.184, 0.533, 0.338, 0.481, 0.1988),
        }
        for name, (sa, sb, ta, tb, mb, profit) in expect.items():
            row = self.r[name]
            with self.subTest(name):
                self.assertAlmostEqual(row["true"][0]["selection"], sa, delta=HALF)
                self.assertAlmostEqual(row["true"][1]["selection"], sb, delta=HALF)
                self.assertAlmostEqual(row["true"][0]["tpr"], ta, delta=HALF)
                self.assertAlmostEqual(row["true"][1]["tpr"], tb, delta=HALF)
                self.assertAlmostEqual(row["mean_score"][1], mb, delta=HALF)
                self.assertAlmostEqual(row["profit"], profit, delta=HALF4)

    def test_recorded_label_audit(self):
        b = self.r["bayes"]
        self.assertAlmostEqual(b["recorded"][1]["ppv"], 0.745, delta=HALF)
        self.assertAlmostEqual(b["true"][1]["ppv"], 0.884, delta=HALF)
        self.assertAlmostEqual(b["recorded"][1]["fpr"], 0.090, delta=HALF)
        self.assertAlmostEqual(b["true"][1]["fpr"], 0.047, delta=HALF)
        self.assertAlmostEqual(b["true"][0]["ppv"], 0.915, delta=HALF)

    def test_calibration_figure(self):
        c = F.calibration_by_group()
        series = {"calib:A:true": [(s, t) for s, _, t, _ in c[0]],
                  "calib:B:true": [(s, t) for s, _, t, _ in c[1]],
                  "calib:B:recorded": [(s, r) for s, r, _, _ in c[1]]}
        for marker, pts in series.items():
            for lang, printed in figure_points(marker).items():
                with self.subTest(marker=marker, lang=lang):
                    self.assertEqual(len(printed), len(pts))
                    for (px, py), (x, y) in zip(printed, pts):
                        self.assertAlmostEqual(px, x, delta=HALF)
                        self.assertAlmostEqual(py, y, delta=HALF)
        self.assertTrue(all(n >= 150 for *_, n in c[0] + c[1]))
        b = dict((s, (r, t)) for s, r, t, _ in c[1])
        self.assertAlmostEqual(b[0.847][0], 0.731, delta=HALF)
        self.assertAlmostEqual(b[0.847][1], 0.874, delta=HALF)
        # B lies below the diagonal with recorded labels at high scores and above it with true labels everywhere
        self.assertTrue(all(t > s for s, _, t, _ in c[1]))


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestDefinitions(unittest.TestCase):
    def test_bayes_decision(self):
        d = F.definitions_experiment()
        for k in (0, 1):
            prev, fpr, implied = d[f"identity_{k}"]
            self.assertAlmostEqual(fpr, implied, places=12)
        worst = max(abs(p - y) for k in (0, 1) for p, y, _ in d["calibration"][k])
        self.assertLessEqual(worst, 0.024)
        self.assertAlmostEqual(d["true"][0]["fpr"], 0.105, delta=HALF)
        self.assertAlmostEqual(d["true"][1]["fpr"], 0.047, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestMitigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = F.mitigation_experiment()

    def test_table(self):
        expect = {  # selection A, B; TPR A, B; PPV A, B; profit
            "bayes": (0.416, 0.207, 0.574, 0.376, 0.915, 0.884, 0.2008),
            "unaware": (0.394, 0.152, 0.548, 0.284, 0.921, 0.911, 0.1971),
            "reweighed": (0.362, 0.212, 0.508, 0.382, 0.929, 0.879, 0.1959),
            "post_parity": (0.308, 0.313, 0.438, 0.538, 0.943, 0.838, 0.1784),
            "post_opportunity": (0.327, 0.256, 0.463, 0.452, 0.938, 0.861, 0.1881),
            "repaired": (0.423, 0.210, 0.583, 0.381, 0.913, 0.883, 0.2005),
            "oracle_opportunity": (0.375, 0.305, 0.525, 0.527, 0.927, 0.842, 0.1929),
        }
        rows = self.r["rows"]
        for name, (sa, sb, ta, tb, pa, pb, profit) in expect.items():
            t = rows[name]["true"]
            with self.subTest(name):
                for got, want in ((t[0]["selection"], sa), (t[1]["selection"], sb), (t[0]["tpr"], ta), (t[1]["tpr"], tb),
                                  (t[0]["ppv"], pa), (t[1]["ppv"], pb)):
                    self.assertAlmostEqual(got, want, delta=HALF)
                self.assertAlmostEqual(rows[name]["profit"], profit, delta=HALF4)
        self.assertAlmostEqual(rows["post_parity"]["true"][1]["fpr"], 0.099, delta=HALF)

    def test_thresholds_and_weights(self):
        rows = self.r["rows"]
        self.assertAlmostEqual(rows["post_parity"]["thresholds"][0], 0.854, delta=HALF)
        self.assertAlmostEqual(rows["post_parity"]["thresholds"][1], 0.621, delta=HALF)
        self.assertAlmostEqual(rows["post_opportunity"]["thresholds"][0], 0.843, delta=HALF)
        self.assertAlmostEqual(rows["post_opportunity"]["thresholds"][1], 0.683, delta=HALF)
        w = self.r["weights"]
        for key, val in {(0, 1): 0.908, (0, 0): 1.181, (1, 1): 1.427, (1, 0): 0.688}.items():
            self.assertAlmostEqual(w[key], val, delta=HALF)

    def test_cost_of_fairness(self):
        rows = self.r["rows"]
        best = rows["bayes"]["profit"]
        self.assertAlmostEqual(100 * (best - rows["post_parity"]["profit"]) / best, 11, delta=0.51)
        self.assertAlmostEqual(100 * (best - rows["oracle_opportunity"]["profit"]) / best, 3.9, delta=0.051)
        # printed rounded numbers give the same percentages
        self.assertAlmostEqual(100 * (0.2008 - 0.1784) / 0.2008, 11, delta=0.51)
        self.assertAlmostEqual(100 * (0.2008 - 0.1929) / 0.2008, 3.9, delta=0.051)
        # the repaired labels beat every mitigation that only sees recorded labels
        for name in ("unaware", "reweighed", "post_parity", "post_opportunity"):
            self.assertGreater(rows["repaired"]["profit"], rows[name]["profit"])
        # no decision beats the unconstrained optimum in expected profit
        self.assertTrue(all(r["profit"] <= best + 1e-12 for r in rows.values()))


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestAudit(unittest.TestCase):
    def test_wilson_table(self):
        a = F.audit_experiment()
        expect = {
            0: {"selection": (515, 1547, 0.310, 0.357), "tpr": (482, 1013, 0.445, 0.507),
                "fpr": (33, 534, 0.044, 0.086), "ppv": (482, 515, 0.911, 0.954)},
            1: {"selection": (115, 453, 0.216, 0.296), "tpr": (98, 219, 0.383, 0.514),
                "fpr": (17, 234, 0.046, 0.113), "ppv": (98, 115, 0.776, 0.906)},
        }
        for k, metrics in expect.items():
            for name, (num, den, lo, hi) in metrics.items():
                got = a[k][name]
                with self.subTest(group=k, metric=name):
                    self.assertEqual((got[0], got[1]), (num, den))
                    self.assertAlmostEqual(got[3][0], lo, delta=HALF)
                    self.assertAlmostEqual(got[3][1], hi, delta=HALF)
        printed = {(515, 1547): 0.333, (482, 1013): 0.476, (33, 534): 0.062, (482, 515): 0.936,
                   (115, 453): 0.254, (98, 219): 0.447, (17, 234): 0.073, (98, 115): 0.852}
        for (num, den), val in printed.items():
            self.assertAlmostEqual(num / den, val, delta=HALF)
        self.assertAlmostEqual(0.514 - 0.383, 0.131, places=9)
        self.assertAlmostEqual(0.507 - 0.445, 0.062, places=9)


if __name__ == "__main__":
    unittest.main()
