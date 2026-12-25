"""Reproduce every number printed in the chapter "Decision Trees and Ensemble Learning"."""
import math
import re
import unittest
from pathlib import Path

from aiguide import trees as tr
from aiguide.memo import memo_module
from aiguide.refplatform import reference_numbers
tr = memo_module(tr)   # expensive experiments cached on disk, see aiguide/memo.py

# The ten customers of the hand-worked split example.
Y10 = [0, 0, 0, 1, 0, 1, 1, 0, 1, 0]
CALLS10 = [0, 1, 1, 2, 0, 3, 4, 2, 5, 0]
BASIC10 = [3, 5, 6, 7]                       # indices on the basic plan
NORTH10 = [0, 1, 2, 3, 5]                    # indices in the north
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
GB_Y = [1.0, 1.2, 1.1, 3.0, 3.3, 5.0]


def _deps():
    try:
        import sklearn  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("scikit-learn/pandas not installed; run `make venv`")


def _counts(idx):
    ys = [Y10[i] for i in idx]
    return [ys.count(0), ys.count(1)]


class TestSplits(unittest.TestCase):
    def test_impurity_of_parent(self):
        self.assertEqual(_counts(range(10)), [6, 4])
        self.assertAlmostEqual(tr.entropy([6, 4]), 0.970951, places=6)
        self.assertAlmostEqual(tr.gini([6, 4]), 0.48)

    def test_three_candidate_splits(self):
        basic = _counts(BASIC10)
        other = _counts([i for i in range(10) if i not in BASIC10])
        self.assertEqual((basic, other), ([1, 3], [5, 1]))
        self.assertAlmostEqual(tr.entropy(basic), 0.811278, places=6)
        self.assertAlmostEqual(tr.entropy(other), 0.650022, places=6)
        self.assertAlmostEqual(tr.information_gain([6, 4], [basic, other]), 0.256426, places=6)
        self.assertAlmostEqual(tr.information_gain([6, 4], [basic, other], tr.gini), 0.163333, places=6)
        north = _counts(NORTH10)
        south = _counts([i for i in range(10) if i not in NORTH10])
        self.assertEqual((north, south), ([3, 2], [3, 2]))
        self.assertAlmostEqual(tr.information_gain([6, 4], [north, south]), 0.0)
        t, g = tr.best_threshold(CALLS10, Y10)
        self.assertEqual(t, 1.5)
        self.assertAlmostEqual(g, 0.609987, places=6)
        self.assertAlmostEqual(tr.entropy([1, 4]), 0.721928, places=6)
        self.assertAlmostEqual(tr.information_gain([6, 4], [[5, 0], [1, 4]], tr.gini), 0.32, places=6)
        self.assertAlmostEqual(0.970951 - 0.5 * 0.721928, 0.609987, places=6)


class TestEnsembles(unittest.TestCase):
    def test_bagging_variance(self):
        self.assertAlmostEqual(tr.bagged_variance(1, 0.3, 1), 1.0)
        self.assertAlmostEqual(tr.bagged_variance(1, 0.3, 10), 0.37)
        self.assertAlmostEqual(tr.bagged_variance(1, 0.3, 100), 0.307)
        self.assertAlmostEqual(tr.bagged_variance(1, 0.05, 10), 0.145)
        self.assertAlmostEqual((1 - 1 / 5000) ** 5000, 0.367843, places=6)
        self.assertAlmostEqual(math.exp(-1), 0.367879, places=6)

    def test_adaboost_round(self):
        eps, alpha, w = tr.adaboost_round([0.1] * 10, [False] * 3 + [True] * 7)
        self.assertAlmostEqual(eps, 0.3)
        self.assertAlmostEqual(alpha, 0.423649, places=6)
        self.assertAlmostEqual(math.exp(alpha), 1.527525, places=6)
        self.assertAlmostEqual(math.exp(-alpha), 0.654654, places=6)
        self.assertAlmostEqual(0.3 * 1.527525 + 0.7 * 0.654654, 0.916515, places=6)
        self.assertAlmostEqual(2 * math.sqrt(0.3 * 0.7), 0.916515, places=6)
        self.assertAlmostEqual(w[0], 1 / 6, places=12)
        self.assertAlmostEqual(w[-1], 1 / 14, places=12)
        self.assertAlmostEqual(sum(w[:3]), 0.5, places=12)

    def test_boosting_by_hand(self):
        h = tr.boost_stumps([1, 2, 3, 4, 5, 6], GB_Y, 3, 0.5)
        mse = [sum((a - b) ** 2 for a, b in zip(GB_Y, f)) / 6 for f in h]
        self.assertEqual([round(v, 4) for v in h[0]], [2.4333] * 6)
        self.assertEqual([round(v, 4) for v in h[1]], [1.7667] * 3 + [3.1] * 3)
        self.assertEqual([round(v, 4) for v in h[2]], [1.5767] * 3 + [2.91] * 2 + [4.05])
        self.assertEqual([round(v, 4) for v in h[3]], [1.3383] * 3 + [3.1483] * 2 + [4.2883])
        self.assertEqual([round(m, 4) for m in mse], [2.1689, 0.8356, 0.2941, 0.1236])
        # Round 1 by hand: residual means of the best stump (split at x <= 3) are -4/3 and +4/3.
        self.assertAlmostEqual(sum(GB_Y) / 6, 2.4333, places=4)
        self.assertAlmostEqual(sum(GB_Y) / 6 - 0.5 * 4 / 3, 1.7667, places=4)


class TestP01Experiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _deps()

    def _auc(self, model, x, y):
        from sklearn.model_selection import StratifiedKFold, cross_validate
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        return cross_validate(model, x, y, cv=cv, scoring="roc_auc", return_train_score=True)

    @reference_numbers
    def test_depth_curve_and_figure(self):
        from sklearn.tree import DecisionTreeClassifier
        x, y = tr.p01_xy()
        x = x.fillna(-1)
        train, test = {}, {}
        for d in DEPTHS + [None]:
            r = self._auc(DecisionTreeClassifier(max_depth=d, random_state=0), x, y)
            train[d], test[d] = r["train_score"].mean(), r["test_score"].mean()
        self.assertEqual(max(DEPTHS, key=lambda d: test[d]), 4)
        self.assertAlmostEqual(test[4], 0.6572, places=4)
        self.assertAlmostEqual(train[None], 1.0)
        self.assertAlmostEqual(test[None], 0.5407, places=4)
        chapter = Path(__file__).resolve().parents[2] / "book/parts/machine-learning/trees-ensembles"
        for lang in ("vi", "en"):
            text = (chapter / f"{lang}.tex").read_text(encoding="utf-8")
            for name, values in (("train", train), ("cv", test)):
                block = re.search(r"%% depth:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name} curve not found")
                pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([int(d) for d, _ in pts], DEPTHS)
                for d, got in pts:
                    self.assertAlmostEqual(got, values[int(d)], delta=0.00005)

    def test_model_families(self):
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.tree import DecisionTreeClassifier

        def family(x, y):
            xf = x.fillna(-1)
            return {
                "logit": self._auc(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), xf, y),
                "tree4": self._auc(DecisionTreeClassifier(max_depth=4, random_state=0), xf, y),
                "rf": self._auc(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0,
                                                       n_jobs=1), xf, y),
                "hgb": self._auc(HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3,
                                                                random_state=0), x, y)}
        x, y = tr.p01_xy()
        lin = {k: round(v["test_score"].mean(), 3) for k, v in family(x, y).items()}
        self.assertEqual(lin, {"logit": 0.699, "tree4": 0.657, "rf": 0.673, "hgb": 0.673})
        self.assertAlmostEqual(tr.oracle_auc(), 0.7013, places=4)
        self.assertAlmostEqual(tr.fold_auc(y.tolist(), tr.p01_true_probabilities()), 0.701, places=3)
        x, y, p = tr.p01_nonlinear()
        self.assertAlmostEqual(sum(y) / len(y), 0.142, places=3)
        self.assertAlmostEqual(tr.fold_auc(y, p), 0.748, places=3)
        non = {k: round(v["test_score"].mean(), 3) for k, v in family(x, y).items()}
        self.assertEqual(non, {"logit": 0.682, "tree4": 0.751, "rf": 0.749, "hgb": 0.751})

    @reference_numbers
    def test_importance_with_noise(self):
        imp, perm, std = tr.importance_with_noise()
        self.assertEqual(sorted(imp, key=imp.get, reverse=True)[:2], ["monthly_spend", "noise"])
        self.assertEqual(sorted(perm, key=perm.get)[0], "noise")
        self.assertEqual(sorted(imp, key=imp.get)[0], "plan")
        self.assertAlmostEqual(imp["noise"], 0.241, places=3)
        self.assertAlmostEqual(imp["plan"], 0.033, places=3)
        self.assertAlmostEqual(perm["plan"], 0.061, places=3)
        self.assertAlmostEqual(perm["noise"], 0.012, places=3)
        self.assertAlmostEqual(std["noise"], 0.007, places=3)
        self.assertAlmostEqual(perm["tenure_months"], 0.075, places=3)
