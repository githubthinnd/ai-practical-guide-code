"""Decision trees and ensemble learning (chapter: Decision Trees and Ensemble Learning).

The impurity measures, the AdaBoost update and the boosting-by-hand example are pure Python; the
experiments on P01 use scikit-learn, imported inside the functions.
"""
import math


# ---------------------------------------------------------------- impurity and splits
def entropy(counts: list[int]) -> float:
    """Entropy in bits of a node with the given class counts."""
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c)


def gini(counts: list[int]) -> float:
    n = sum(counts)
    return 1 - sum((c / n) ** 2 for c in counts)


def information_gain(parent: list[int], children: list[list[int]], impurity=entropy) -> float:
    """Impurity of the parent minus the size-weighted impurity of the children."""
    n = sum(parent)
    return impurity(parent) - sum(sum(ch) / n * impurity(ch) for ch in children)


def best_threshold(xs: list[float], ys: list[int]) -> tuple[float, float]:
    """Try every midpoint between consecutive distinct values; return (threshold, gain)."""
    values = sorted(set(xs))
    best = (None, -1.0)
    parent = [ys.count(0), ys.count(1)]
    for a, b in zip(values, values[1:]):
        t = (a + b) / 2
        left = [y for x, y in zip(xs, ys) if x <= t]
        right = [y for x, y in zip(xs, ys) if x > t]
        g = information_gain(parent, [[left.count(0), left.count(1)], [right.count(0), right.count(1)]])
        if g > best[1]:
            best = (t, g)
    return best


# ---------------------------------------------------------------- bagging
def bagged_variance(sigma2: float, rho: float, b: int) -> float:
    """Variance of the average of b identically distributed predictors with pairwise correlation rho."""
    return rho * sigma2 + (1 - rho) * sigma2 / b


# ---------------------------------------------------------------- boosting
def adaboost_round(weights: list[float], correct: list[bool]) -> tuple[float, float, list[float]]:
    """One AdaBoost round: weighted error, the learner's weight alpha, and the renormalized weights."""
    eps = sum(w for w, c in zip(weights, correct) if not c)
    alpha = 0.5 * math.log((1 - eps) / eps)
    new = [w * math.exp(-alpha if c else alpha) for w, c in zip(weights, correct)]
    z = sum(new)
    return eps, alpha, [w / z for w in new]


def boost_stumps(xs: list[float], ys: list[float], rounds: int, lr: float):
    """Gradient boosting for squared loss with depth-1 trees: each stump fits the current residuals.
    Returns the predictions after each round (round 0 is the mean)."""
    f = [sum(ys) / len(ys)] * len(ys)
    history = [f[:]]
    for _ in range(rounds):
        r = [y - p for y, p in zip(ys, f)]                       # negative gradient of (y - f)^2 / 2
        best = None
        for t in sorted(set(xs))[:-1]:
            left = [ri for x, ri in zip(xs, r) if x <= t]
            right = [ri for x, ri in zip(xs, r) if x > t]
            ml, mr = sum(left) / len(left), sum(right) / len(right)
            sse = sum((ri - ml) ** 2 for ri in left) + sum((ri - mr) ** 2 for ri in right)
            if best is None or sse < best[0]:
                best = (sse, t, ml, mr)
        _, t, ml, mr = best
        f = [p + lr * (ml if x <= t else mr) for x, p in zip(xs, f)]
        history.append(f[:])
    return history


# ---------------------------------------------------------------- experiments on P01
def p01_xy(drop_leak: bool = True, n: int = 5000):
    """P01 as a numeric matrix for tree models (trees need no scaling; categories as codes)."""
    from aiguide import datasets as ds
    df = ds.to_dataframe(ds.p01_churn(n))
    x = df.drop(columns=["churn", "customer_id"] + (["retention_offer"] if drop_leak else []))
    x["region"] = x["region"].cat.codes
    x["plan"] = x["plan"].cat.codes
    x["days_since_login"] = x["days_since_login"].astype("float")
    return x, df["churn"]


def oracle_auc() -> float:
    """AUC of the true churn probabilities of the P01 generator: no model can do better on average."""
    from sklearn.metrics import roc_auc_score
    from aiguide import datasets as ds
    return float(roc_auc_score([r["churn"] for r in ds.p01_churn()], p01_true_probabilities()))


def p01_true_probabilities() -> list[float]:
    """The churn probability that the P01 generator used for each customer."""
    from aiguide import datasets as ds
    rows = ds.p01_churn()
    plans = ["basic", "standard", "premium"]
    p = []
    for r in rows:
        login = r["days_since_login"] if r["days_since_login"] is not None else 30
        z = (-1.2 - 0.04 * r["tenure_months"] + 0.35 * r["support_calls_90d"] - 0.5 * plans.index(r["plan"])
             + 0.03 * login + (0.4 if r["region"] == "highlands" else 0.0))
        p.append(1 / (1 + math.exp(-z)))
    return p


def p01_nonlinear(seed: int = 7, n: int = 20000):
    """The same P01 features with a new label from a known rule-based model: churn risk jumps when a
    new customer calls support often, or when a basic-plan customer stops logging in. Returns
    (x, y, true probabilities)."""
    import random
    x, _ = p01_xy(n=n)
    rng = random.Random(seed)
    p, y = [], []
    for calls, tenure, plan, login in zip(x["support_calls_90d"], x["tenure_months"], x["plan"],
                                          x["days_since_login"]):
        login = 30 if math.isnan(login) else login
        z = -2.5 + 3.5 * (calls >= 3 and tenure < 12) + 3.0 * (plan == 0 and login > 14)
        pi = 1 / (1 + math.exp(-z))
        p.append(pi)
        y.append(int(rng.random() < pi))
    return x, y, p


def importance_with_noise(seed: int = 0):
    """Random forest on P01 plus a pure-noise column with many distinct values. Returns the impurity
    importance and the permutation importance (on a held-out split) of every column."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    x, y = p01_xy()
    x = x.fillna(-1)
    x["noise"] = np.random.default_rng(seed).random(len(x))
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(xtr, ytr)
    perm = permutation_importance(rf, xte, yte, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1)
    return (dict(zip(x.columns, rf.feature_importances_)), dict(zip(x.columns, perm.importances_mean)),
            dict(zip(x.columns, perm.importances_std)))


def fold_auc(y, scores, folds: int = 5, seed: int = 0) -> float:
    """Mean AUC of fixed scores over the same stratified folds used for the models."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    import numpy as np
    y, scores = np.asarray(y), np.asarray(scores)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return float(np.mean([roc_auc_score(y[te], scores[te]) for _, te in cv.split(scores.reshape(-1, 1), y)]))
