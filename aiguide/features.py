"""Data preparation and feature engineering (chapter: Data Preparation and Feature Engineering).

Every example runs on the P01 table (aiguide.datasets.p01_churn). Functions that need NumPy, pandas or
scikit-learn import them inside, so the module can be imported without them.
"""
import math

NUMERIC = ["tenure_months", "monthly_spend", "support_calls_90d", "days_since_login"]


# ---------------------------------------------------------------- exploration
def single_feature_auc(scores: list[float], labels: list[int]) -> float:
    """AUC of one feature used directly as a score: the share of (positive, negative) pairs it
    orders correctly, ties counting one half. Values far from 0.5 in either direction are signals."""
    pos = sorted(s for s, y in zip(scores, labels) if y == 1)
    neg = sorted(s for s, y in zip(scores, labels) if y == 0)
    wins, j, k = 0.0, 0, 0
    for p in pos:                       # count negatives below p (wins) and equal to p (ties)
        while j < len(neg) and neg[j] < p:
            j += 1
        k = j
        while k < len(neg) and neg[k] == p:
            k += 1
        wins += j + 0.5 * (k - j)
    return wins / (len(pos) * len(neg))


# ---------------------------------------------------------------- encoding
def target_encode(categories: list[str], labels: list[int], m: float) -> dict[str, float]:
    """Smoothed target encoding: (n_c * mean_c + m * global_mean) / (n_c + m)."""
    prior = sum(labels) / len(labels)
    stats: dict[str, list[int]] = {}
    for c, y in zip(categories, labels):
        s = stats.setdefault(c, [0, 0])
        s[0] += 1
        s[1] += y
    return {c: (s[1] + m * prior) / (s[0] + m) for c, s in stats.items()}


def out_of_fold_target_encode(categories: list[str], labels: list[int], m: float, folds: int = 5,
                              seed: int = 0) -> list[float]:
    """Encode each row with statistics computed on the other folds only."""
    import random
    idx = list(range(len(labels)))
    random.Random(seed).shuffle(idx)
    fold_of = {i: f % folds for f, i in enumerate(idx)}
    out = [0.0] * len(labels)
    for f in range(folds):
        train = [i for i in idx if fold_of[i] != f]
        table = target_encode([categories[i] for i in train], [labels[i] for i in train], m)
        prior = sum(labels[i] for i in train) / len(train)
        for i in idx:
            if fold_of[i] == f:
                out[i] = table.get(categories[i], prior)
    return out


def cyclical(hour: float, period: float = 24) -> tuple[float, float]:
    """Map an hour onto the unit circle, so that 23:00 and 00:00 are close."""
    angle = 2 * math.pi * hour / period
    return math.sin(angle), math.cos(angle)


# ---------------------------------------------------------------- pipelines (scikit-learn)
def p01_pipeline(drop_leak: bool = True):
    """Preprocessing and logistic regression for P01, assembled so every step is fitted on training
    folds only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    columns = [("num", numeric, NUMERIC),
               ("region", OneHotEncoder(drop="first"), ["region"]),
               ("plan", OrdinalEncoder(categories=[["basic", "standard", "premium"]]), ["plan"])]
    if not drop_leak:
        columns.append(("offer", "passthrough", ["retention_offer"]))
    pre = ColumnTransformer(columns)
    return Pipeline([("pre", pre), ("model", LogisticRegression(C=1.0, max_iter=1000))])


def cv_auc(pipeline, x, y, folds: int = 5, seed: int = 0) -> float:
    """Mean ROC-AUC over stratified folds."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return float(cross_val_score(pipeline, x, y, cv=cv, scoring="roc_auc").mean())
