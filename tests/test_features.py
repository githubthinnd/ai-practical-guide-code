"""Reproduce every number printed in the chapter "Data Preparation and Feature Engineering"."""
import math
import random
import unittest

from aiguide import datasets as ds
from aiguide import features as fe
from aiguide import statistics as st


def _deps():
    try:
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("numpy/pandas/scikit-learn not installed; run `make venv`")


class TestPureFunctions(unittest.TestCase):
    def test_single_feature_auc(self):
        self.assertEqual(fe.single_feature_auc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertEqual(fe.single_feature_auc([4, 3, 2, 1], [0, 0, 1, 1]), 0.0)
        self.assertEqual(fe.single_feature_auc([1, 1, 1, 1], [0, 1, 0, 1]), 0.5)

    def test_target_encode_by_hand(self):
        enc = fe.target_encode(["a", "a", "a", "b"], [1, 1, 0, 0], m=2)
        self.assertAlmostEqual(enc["a"], (2 + 2 * 0.5) / (3 + 2))      # 0.6
        self.assertAlmostEqual(enc["b"], (0 + 2 * 0.5) / (1 + 2))      # 0.333...

    def test_cyclical(self):
        d_23_0 = math.dist(fe.cyclical(23), fe.cyclical(0))
        self.assertAlmostEqual(d_23_0, 0.261052, places=6)
        self.assertAlmostEqual(d_23_0, 2 * math.sin(math.pi / 24), places=12)
        self.assertAlmostEqual(math.dist(fe.cyclical(0), fe.cyclical(12)), 2.0, places=12)


class TestP01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _deps()
        cls.df = ds.to_dataframe(ds.p01_churn())
        cls.y = cls.df.churn.tolist()

    def test_exploration(self):
        df = self.df
        aucs = {}
        for c in ["tenure_months", "monthly_spend", "support_calls_90d", "days_since_login", "retention_offer"]:
            s = df[c].astype("float")
            aucs[c] = round(fe.single_feature_auc(s.fillna(s.median()).tolist(), self.y), 4)
        self.assertEqual(aucs, {"tenure_months": 0.3798, "monthly_spend": 0.4274, "support_calls_90d": 0.5966,
                                "days_since_login": 0.5391, "retention_offer": 0.9095})
        self.assertAlmostEqual(df.tenure_months.mean(), 17.84, places=2)
        self.assertEqual(df.tenure_months.median(), 13)
        self.assertAlmostEqual(df.tenure_months.skew(), 1.41, places=2)

    def test_missing(self):
        df = self.df
        miss = df.days_since_login.isna()
        self.assertEqual(int(miss.sum()), 232)
        self.assertAlmostEqual(float(miss.mean()), 0.0464)
        self.assertAlmostEqual(float(df.churn[miss].mean()), 0.2155, places=4)
        self.assertAlmostEqual(float(df.churn[~miss].mean()), 0.1783, places=4)
        k1, n1 = int(df.churn[miss].sum()), int(miss.sum())
        k2, n2 = int(df.churn[~miss].sum()), int((~miss).sum())
        self.assertAlmostEqual(st.two_prop_test(k1, n1, k2, n2)[2], 0.15, places=2)  # not significant
        x = df.days_since_login.astype(float)
        self.assertAlmostEqual(x.std(), 7.14, places=2)
        self.assertAlmostEqual(x.fillna(x.mean()).std(), 6.98, places=2)
        self.assertEqual(x.median(), 4)

    def test_region_target_encoding(self):
        enc = fe.target_encode(self.df.region.astype(str).tolist(), self.y, m=20)
        self.assertEqual({k: round(v, 4) for k, v in enc.items()},
                         {"north": 0.1803, "south": 0.1673, "central": 0.183, "highlands": 0.2088})
        self.assertAlmostEqual((106 + 20 * 0.18) / (505 + 20), 0.208762, places=6)
        self.assertEqual(int(self.df[self.df.region == "highlands"].churn.sum()), 106)
        self.assertEqual(int((self.df.region == "highlands").sum()), 505)
        self.assertAlmostEqual(106 / 505, 0.209901, places=6)

    def test_target_encoding_leak(self):
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        rng = random.Random(1)
        cats = [f"K{rng.randrange(1000)}" for _ in self.y]          # unrelated to the label
        cv = StratifiedKFold(5, shuffle=True, random_state=0)

        def auc(values):
            return cross_val_score(LogisticRegression(), np.array(values).reshape(-1, 1), self.y,
                                   cv=cv, scoring="roc_auc").mean()
        full0 = fe.target_encode(cats, self.y, m=0)
        full20 = fe.target_encode(cats, self.y, m=20)
        self.assertAlmostEqual(auc([full0[c] for c in cats]), 0.807, places=3)
        self.assertAlmostEqual(auc([full20[c] for c in cats]), 0.801, places=3)
        self.assertAlmostEqual(auc(fe.out_of_fold_target_encode(cats, self.y, m=20)), 0.517, places=3)

    def test_conditioning(self):
        import numpy as np
        x = self.df[["tenure_months", "monthly_spend"]].to_numpy(float)
        raw = np.c_[np.ones(len(x)), x]
        z = (x - x.mean(0)) / x.std(0)
        std = np.c_[np.ones(len(z)), z]
        self.assertAlmostEqual(np.linalg.cond(raw.T @ raw), 359374, delta=1)
        self.assertAlmostEqual(np.linalg.cond(std.T @ std), 1.016, places=3)
        self.assertAlmostEqual(x[:, 1].mean(), 216.12, places=2)
        self.assertAlmostEqual(x[:, 1].std(), 108.52, places=2)
        self.assertAlmostEqual(self.df.monthly_spend.skew(), 1.81, places=2)
        self.assertAlmostEqual(np.log(self.df.monthly_spend).skew(), 0.19, places=2)

    def test_mutual_information(self):
        import pandas as pd

        def mi(col):
            table = pd.crosstab(self.df[col], self.df.churn, normalize=True).to_numpy().tolist()
            return round(st.mutual_information(table), 4)
        self.assertEqual(mi("region"), 0.0007)
        self.assertEqual(mi("plan"), 0.0142)
        self.assertEqual(mi("support_calls_90d"), 0.0222)
        self.assertEqual(mi("retention_offer"), 0.4004)
        self.assertAlmostEqual(st.entropy([0.82, 0.18]), 0.680077, places=6)

    def test_pipeline(self):
        x = self.df.drop(columns=["churn", "customer_id"])
        self.assertAlmostEqual(fe.cv_auc(fe.p01_pipeline(True), x, self.df.churn), 0.700, places=3)
        self.assertAlmostEqual(fe.cv_auc(fe.p01_pipeline(False), x, self.df.churn), 0.943, places=3)
        p = fe.p01_pipeline(True)
        p.set_params(pre__num__impute__add_indicator=False)
        self.assertAlmostEqual(fe.cv_auc(p, x, self.df.churn), 0.700, places=3)
        p = fe.p01_pipeline(True).fit(x, self.df.churn)
        self.assertEqual(len(p.named_steps["pre"].get_feature_names_out()), 9)
