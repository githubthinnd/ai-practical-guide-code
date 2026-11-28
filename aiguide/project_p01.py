"""Project P01: a reference solution of the churn prediction milestones (Appendix F).

Every milestone reuses the functions of the chapter that set it: the generator (aiguide.datasets), the fingerprint
(aiguide.scientific), the leak-free pipeline (aiguide.features), the tree models (aiguide.trees), the economics and the
generator's true probabilities (aiguide.framing), the capacity policy and bootstrap (aiguide.capstone). Seeds are
arguments; the generator's seed is 2026. Money is in thousand dong; the economics (value 2400, offer 100, save rate 0.3)
are the illustrative assumptions of the problem-framing chapter. Requires numpy, pandas and scikit-learn.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def logistic_l2_newton(X, y, C, steps=30):
    """From-scratch L2 logistic regression with the same
    objective as scikit-learn: sum of log losses plus
    ||w||^2 / (2C); the intercept is not penalized."""
    A = np.c_[np.ones(len(X)), X]
    w = np.zeros(A.shape[1])
    pen = np.r_[0.0, np.ones(X.shape[1]) / C]
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        w -= np.linalg.solve(H, g)
    return w


def profit_threshold(score, y, value, cost, save):
    """Threshold on `score` that maximizes the realized profit
    sum over contacted customers of save * y * value - cost
    (contact when score >= threshold)."""
    order = np.argsort(-score, kind="stable")
    gain = np.cumsum(save * y[order] * value - cost)
    k = int(np.argmax(gain))
    return float(score[order][k]), float(gain[k])


def bootstrap_ci(y, score, metric, reps=2000, seed=0):
    """95% percentile interval of metric(y, score) when the
    test customers are resampled with replacement."""
    rng = np.random.default_rng(seed)
    n, stats = len(y), []
    while len(stats) < reps:
        i = rng.integers(0, n, n)
        if 0 < y[i].sum() < n:
            stats.append(metric(y[i], score[i]))
    return np.percentile(stats, [2.5, 97.5]).tolist()


# ---------------------------------------------- shared data and split
def frame():
    """The P01 table as a DataFrame and the label vector."""
    from aiguide.datasets import p01_churn, to_dataframe
    df = to_dataframe(p01_churn())
    df["days_since_login"] = df["days_since_login"].astype("float")
    return df, df["churn"].to_numpy()


def four_way(n: int = 5000, seed: int = 0) -> dict:
    """Disjoint index sets: train 2000, calibration 1000, validation 1000, test 1000. The test set is used only for the
    final report, never for a choice."""
    idx = np.random.default_rng(seed).permutation(n)
    return {"train": idx[:2000], "cal": idx[2000:3000], "val": idx[3000:4000], "test": idx[4000:]}


# ---------------------------------------------- milestone 0: environment, data and exploration
def m0_report() -> dict:
    """Fingerprint of the generated table, column types, missing values, churn rate overall and by group, and the
    retention-offer cross-tab that exposes the leak."""
    from aiguide.datasets import p01_churn
    from aiguide.scientific import fingerprint
    rows = p01_churn()
    df, y = frame()
    miss = df["days_since_login"].isna().to_numpy()
    tenure_band = np.digitize(df["tenure_months"], [12, 36])
    rate = lambda m: float(y[m].mean())
    return {"fingerprint": fingerprint(rows)[:16], "n": len(rows), "columns": len(rows[0]),
            "churn": float(y.mean()), "missing_login": int(miss.sum()),
            "missing_any_other": int(df.drop(columns=["days_since_login"]).isna().to_numpy().sum()),
            "by_plan": {p: rate(df["plan"].to_numpy() == p) for p in ("basic", "standard", "premium")},
            "by_region": {r: rate(df["region"].to_numpy() == r) for r in ("north", "central", "south", "highlands")},
            "by_tenure": {b: rate(tenure_band == b) for b in range(3)},
            "by_missing": {"missing": rate(miss), "present": rate(~miss)},
            "calls3": {"ge3": rate(df["support_calls_90d"].to_numpy() >= 3), "lt3": rate(df["support_calls_90d"].to_numpy() < 3)},
            "offer": {"share": float(df["retention_offer"].mean()), "churn_if_offer": rate(df["retention_offer"].to_numpy() == 1),
                      "churn_if_none": rate(df["retention_offer"].to_numpy() == 0)},
            "spend_median": float(df["monthly_spend"].median()), "tenure_median": float(df["tenure_months"].median())}


# ---------------------------------------------- milestone 1: the baseline model
FEATURE_NAMES = ["tenure_months", "monthly_spend", "support_calls_90d", "days_since_login", "login_missing",
                 "region=highlands", "region=north", "region=south", "plan"]


def m1_baseline(C: float = 1.0, seed: int = 0) -> dict:
    """L2 logistic regression (the leak-free pipeline of the feature-engineering chapter) fitted on the 2000 training
    customers: validation log loss against the base-rate model, the coefficients per standard deviation sorted by
    magnitude with their odds ratios, and a refit to check that the run repeats exactly."""
    from sklearn.metrics import log_loss
    from aiguide.features import p01_pipeline
    df, y = frame()
    s = four_way(len(y), seed)
    tr, va = s["train"], s["val"]
    pipe = p01_pipeline().set_params(model__C=C).fit(df.iloc[tr], y[tr])
    q = pipe.predict_proba(df.iloc[va])[:, 1]
    again = p01_pipeline().set_params(model__C=C).fit(df.iloc[tr], y[tr]).predict_proba(df.iloc[va])[:, 1]
    names = list(pipe[:-1].get_feature_names_out())
    coef = pipe[-1].coef_[0]
    order = np.argsort(-np.abs(coef), kind="stable")
    return {"names": names, "log_loss": float(log_loss(y[va], q)),
            "log_loss_base": float(log_loss(y[va], np.full(len(va), y[tr].mean()))),
            "coef": [(FEATURE_NAMES[i], float(coef[i]), float(math.exp(coef[i]))) for i in order],
            "intercept": float(pipe[-1].intercept_[0]), "repeat_max_diff": float(np.max(np.abs(q - again)))}


def m1_scratch_check(n: int = 300, C: float = 1.0, seed: int = 0) -> dict:
    """Coefficients of scikit-learn (tight tolerance) and of `logistic_l2_newton` on the transformed features of a
    random subsample of `n` training customers."""
    from sklearn.linear_model import LogisticRegression
    from aiguide.features import p01_pipeline
    df, y = frame()
    tr = four_way(len(y), seed)["train"]
    sub = np.random.default_rng(seed).choice(tr, n, replace=False)
    pre = p01_pipeline()[:-1].fit(df.iloc[sub])
    Z = pre.transform(df.iloc[sub])
    sk = LogisticRegression(C=C, tol=1e-12, max_iter=10_000).fit(Z, y[sub])
    w = logistic_l2_newton(Z, y[sub].astype(float), C)
    ref = np.r_[sk.intercept_, sk.coef_[0]]
    return {"max_diff": float(np.max(np.abs(ref - w))), "n": n, "k": len(w)}


# ---------------------------------------------- milestone 2: evaluation, calibration and threshold
GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
VALUE, COST, SAVE = 2400.0, 100.0, 0.3


def m2_nested(seed: int = 0) -> dict:
    """Choose C on the training customers by 5-fold CV of average precision; nested 5x5 CV for an unbiased score."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
    from aiguide.features import p01_pipeline
    df, y = frame()
    tr = four_way(len(y), seed)["train"]
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    outer = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
    gs = GridSearchCV(p01_pipeline(), {"model__C": list(GRID)}, cv=inner, scoring="average_precision")
    gs.fit(df.iloc[tr], y[tr])
    nested = cross_val_score(gs, df.iloc[tr], y[tr], cv=outer, scoring="average_precision")
    return {"best_C": float(gs.best_params_["model__C"]), "cv_best": float(gs.best_score_),
            "nested": float(nested.mean()), "nested_sd": float(nested.std(ddof=1)),
            "cv_by_C": {float(c): float(m) for c, m in zip(GRID, gs.cv_results_["mean_test_score"])}}


def m2_evaluate(C: float = 1.0, seed: int = 0) -> dict:
    """With C chosen by `m2_nested`: test AP and ROC-AUC with bootstrap intervals; Platt and isotonic calibration fitted
    on the calibration customers, ECE (10 bins) and Brier before and after on the test customers; the profit-maximizing
    threshold chosen on the validation customers and the realized and expected profit it gives on the test customers;
    recall and precision by tenure band and by region at that threshold."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from aiguide.evaluation import ece
    from aiguide.features import p01_pipeline
    from aiguide.framing import break_even, expected_profit, p01_arrays
    df, y = frame()
    s = four_way(len(y), seed)
    tr, ca, va, te = s["train"], s["cal"], s["val"], s["test"]
    _, _, p_true = p01_arrays()
    pipe = p01_pipeline().set_params(model__C=C).fit(df.iloc[tr], y[tr])
    raw = {k: pipe.predict_proba(df.iloc[i])[:, 1] for k, i in s.items()}
    logit = lambda q: np.log(q / (1 - q)).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(raw["cal"]), y[ca])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(raw["cal"], y[ca])
    cal = {"raw": lambda q: q, "platt": lambda q: platt.predict_proba(logit(q))[:, 1], "isotonic": iso.predict}
    out = {"C": C, "base_rate_test": float(y[te].mean()), "n": {k: len(v) for k, v in s.items()}}
    qt = raw["test"]
    out["ap"] = float(average_precision_score(y[te], qt))
    out["ap_ci"] = bootstrap_ci(y[te], qt, average_precision_score, seed=seed)
    out["auc"] = float(roc_auc_score(y[te], qt))
    out["auc_ci"] = bootstrap_ci(y[te], qt, roc_auc_score, seed=seed)
    out["oracle_ap"] = float(average_precision_score(y[te], p_true[te]))
    out["oracle_auc"] = float(roc_auc_score(y[te], p_true[te]))
    out["calibration"] = {k: {"ece": ece(y[te].tolist(), f(qt).tolist(), 10), "brier": float(brier_score_loss(y[te], f(qt))),
                              "ece_cal": ece(y[ca].tolist(), f(raw["cal"]).tolist(), 10),
                              "ece_val": ece(y[va].tolist(), f(raw["val"]).tolist(), 10)}
                          for k, f in cal.items()}
    out["oracle_ece"] = ece(y[te].tolist(), p_true[te].tolist(), 10)
    out["chosen_calibration"] = min(cal, key=lambda k: out["calibration"][k]["ece_val"])
    thr, val_gain = profit_threshold(raw["val"], y[va].astype(float), VALUE, COST, SAVE)
    c = qt >= thr
    out["threshold"] = {"chosen": thr, "val_profit": val_gain, "break_even": break_even(VALUE, COST, SAVE),
                        "test_contacted": int(c.sum()), "test_realized": float(np.sum(c * (SAVE * y[te] * VALUE - COST))),
                        "test_expected": expected_profit(p_true[te], c, VALUE, COST, SAVE),
                        "everyone_expected": expected_profit(p_true[te], np.ones(len(te), bool), VALUE, COST, SAVE),
                        "oracle_expected": expected_profit(p_true[te], p_true[te] > break_even(VALUE, COST, SAVE),
                                                           VALUE, COST, SAVE)}
    tenure = np.digitize(df["tenure_months"].to_numpy()[te], [12, 36])
    region = df["region"].to_numpy()[te]
    yt = y[te]

    def pr(m):
        tp = int((c & m & (yt == 1)).sum())
        return {"n": int(m.sum()), "churn": float(yt[m].mean()), "recall": tp / max(1, int((m & (yt == 1)).sum())),
                "precision": tp / max(1, int((c & m).sum())), "contacted": int((c & m).sum())}
    out["slices"] = {**{f"tenure{b}": pr(tenure == b) for b in range(3)},
                     **{r: pr(region == r) for r in ("north", "central", "south", "highlands")}}
    return out


# ---------------------------------------------- milestone 3: leak-free features
COLUMN_TIMES = {  # column: (when the value is created in the business process, available at prediction time?)
    "customer_id": ("khi đăng ký", True), "region": ("khi đăng ký", True), "plan": ("khi đăng ký, đổi khi khách đổi gói", True),
    "tenure_months": ("tính từ ngày đăng ký", True), "monthly_spend": ("hóa đơn tháng trước", True),
    "support_calls_90d": ("tổng đài, 90 ngày trước ngày dự đoán", True),
    "days_since_login": ("nhật ký đăng nhập trước ngày dự đoán", True),
    "retention_offer": ("nhóm giữ chân ghi SAU khi khách xin hủy", False),
}


def m3_leak(seed: int = 0) -> dict:
    """Evidence for the leak (single-column AUC, churn rate by offer, share of churners with an offer) and the 5-fold
    stratified CV AUC of the pipeline with and without the dropped column."""
    from aiguide.features import cv_auc, p01_pipeline, single_feature_auc
    df, y = frame()
    singles = {}
    for c in ("tenure_months", "monthly_spend", "support_calls_90d", "retention_offer"):
        a = single_feature_auc(df[c].tolist(), y.tolist())
        singles[c] = max(a, 1 - a)
    offer = df["retention_offer"].to_numpy()
    return {"singles": singles, "offer_given_churn": float(offer[y == 1].mean()),
            "offer_given_stay": float(offer[y == 0].mean()),
            "auc_clean": cv_auc(p01_pipeline(True), df, y, seed=seed),
            "auc_leaky": cv_auc(p01_pipeline(False), df, y, seed=seed)}


def m3_fit_only_on_fit_data(seed: int = 0) -> dict:
    """Fit the pipeline on the training customers and compare its learned statistics (imputation median, scaler mean)
    with the statistics of the training rows and of all rows."""
    from aiguide.features import NUMERIC, p01_pipeline
    df, y = frame()
    tr = four_way(len(y), seed)["train"]
    pipe = p01_pipeline().fit(df.iloc[tr], y[tr])
    num = pipe.named_steps["pre"].named_transformers_["num"]
    med = num.named_steps["impute"].statistics_
    return {"median_fit": med.tolist(), "median_train": df.iloc[tr][NUMERIC].median().tolist(),
            "median_all": df[NUMERIC].median().tolist(),
            "mean_scale": num.named_steps["scale"].mean_[:4].tolist(),
            "mean_train_imputed": df.iloc[tr][NUMERIC].fillna(df.iloc[tr][NUMERIC].median()).mean().tolist()}


# ---------------------------------------------- milestone 4: comparing model families
def _families():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=1),
            "boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3, random_state=0)}


def m4_compare(seed: int = 0, reps: int = 2000) -> dict:
    """The three families of the trees chapter on the same stratified 5 folds and the same inputs (missing login -> -1
    for the linear model and the forest; native missing values for boosting): mean fold AUC, the AUC of the pooled
    out-of-fold scores with a bootstrap interval, the paired bootstrap interval of logistic minus each other family, and
    the oracle (true probabilities) on the same folds and pooled."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from aiguide.trees import fold_auc, p01_true_probabilities, p01_xy
    x, yy = p01_xy()
    y = yy.to_numpy()
    p = np.array(p01_true_probabilities())
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = {}
    folds = {}
    for name, model in _families().items():
        xi = x if name == "boosting" else x.fillna(-1)
        o, f = np.zeros(len(y)), []
        for a, b in cv.split(xi, y):
            o[b] = model.fit(xi.iloc[a], y[a]).predict_proba(xi.iloc[b])[:, 1]
            f.append(roc_auc_score(y[b], o[b]))
        oof[name], folds[name] = o, float(np.mean(f))
    oof["oracle"], folds["oracle"] = p, fold_auc(y, p, seed=seed)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in oof}
    n = len(y)
    for _ in range(reps):
        i = rng.integers(0, n, n)
        for k, s in oof.items():
            boots[k].append(roc_auc_score(y[i], s[i]))
    out = {}
    for k, s in oof.items():
        out[k] = {"fold": folds[k], "pooled": float(roc_auc_score(y, s)),
                  "ci": np.percentile(boots[k], [2.5, 97.5]).tolist(),
                  "gap": float(roc_auc_score(y, p) - roc_auc_score(y, s))}
    for k in ("forest", "boosting"):
        d = np.array(boots["logreg"]) - np.array(boots[k])
        out[f"logreg_minus_{k}"] = {"mean": float(roc_auc_score(y, oof["logreg"]) - roc_auc_score(y, oof[k])),
                                    "ci": np.percentile(d, [2.5, 97.5]).tolist()}
    return out


# true coefficients of the generator per raw unit, from aiguide.datasets.p01_churn
TRUE_COEF = {"tenure_months": -0.04, "support_calls_90d": 0.35, "plan": -0.5, "days_since_login": 0.03,
             "region": None, "monthly_spend": 0.0}


def m4_importance(seed: int = 0) -> dict:
    """Permutation importance (drop in AUC, 10 repeats) of the logistic model on a held-out 30% validation split, next
    to the generator's coefficient times the feature's standard deviation (the effect of one standard deviation on the
    log-odds); the highlands effect is reported for the region code."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    from aiguide.trees import p01_xy
    x, y = p01_xy()
    x = x.fillna(-1)
    xtr, xva, ytr, yva = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    model = _families()["logreg"].fit(xtr, ytr)
    perm = permutation_importance(model, xva, yva, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1)
    imp = dict(zip(x.columns, perm.importances_mean.tolist()))
    sd = x.std()
    hl = (x["region"] == 1).astype(float)          # region codes are alphabetical: highlands is code 1
    effect = {c: abs(k) * float(sd[c]) for c, k in TRUE_COEF.items() if k is not None}
    effect["region"] = 0.4 * float(hl.std())
    return {"perm": imp, "effect": effect, "rank_perm": sorted(imp, key=imp.get, reverse=True),
            "rank_effect": sorted(effect, key=effect.get, reverse=True)}


# ---------------------------------------------- milestone 5: problem statement and success criteria
CAPACITY = 75                                   # calls per campaign on the 1500 test customers (5%), as in the chapter


def m5_models_at_capacity(seed: int = 0, capacity: int = CAPACITY) -> dict:
    """Expected profit (true probabilities) of contacting at most `capacity` of the 1500 test customers of the framing
    split, only above break-even: random choice (mean over 200 draws), the three-call rule, logistic regression, random
    forest, gradient boosting and the oracle; precision of each list; bootstrap interval of logistic minus the rule."""
    from aiguide.capstone import bootstrap_uplift, capacity_policy
    from aiguide.framing import break_even, expected_profit, p01_arrays, split
    from sklearn.metrics import roc_auc_score
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    pt, be = p[te], break_even(VALUE, COST, SAVE)
    scores = {}
    for name, model in _families().items():
        scores[name] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    rule = X[te, 2] + 1e-3 * scores["logreg"]
    pol = {"rule": capacity_policy(rule, capacity, 2.5), "oracle": capacity_policy(pt, capacity, be)}
    for k in ("logreg", "forest", "boosting"):
        pol[k] = capacity_policy(scores[k], capacity, be)
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(200):
        c = np.zeros(len(te), bool)
        c[rng.choice(len(te), capacity, replace=False)] = True
        rand.append(expected_profit(pt, c, VALUE, COST, SAVE))
    out = {"break_even": be, "random": float(np.mean(rand)), "base_rate": float(pt.mean())}
    for k, c in pol.items():
        out[k] = {"profit": expected_profit(pt, c, VALUE, COST, SAVE), "contacted": int(c.sum()),
                  "precision": float(pt[c].mean()),
                  "auc": float(roc_auc_score(y[te], scores[k])) if k in scores else None}
    d, ci = bootstrap_uplift(pt, pol["logreg"], pol["rule"])
    out["uplift"], out["uplift_ci"] = d, ci
    return out


def m5_experiment_design(precision: float, capacity: int = CAPACITY, z_a: float = 1.645, z_b: float = 1.282) -> dict:
    """Holdout test of the save rate s among customers the model would contact (churn rate `precision` without the
    offer): customers per arm to tell s = 0.3 from s = 0 is not the question; the question is whether s clears the
    break-even save rate cost / (precision * value). Customers per arm (one-sided 5%, power 90%) to detect the assumed
    s = 0.3 against that break-even, and the number of campaigns this takes at `capacity` contacts per campaign."""
    from aiguide.serving import per_arm
    s_be = COST / (precision * VALUE)
    p_be = precision * (1 - s_be)                   # churn rate of treated customers if s were exactly break-even
    p_assumed = precision * (1 - SAVE)
    n = per_arm(p_assumed, p_be, z_a, z_b)
    return {"s_break_even": s_be, "churn_control": precision, "churn_treated": p_assumed, "churn_at_be": p_be,
            "per_arm": n, "campaigns": math.ceil(n / capacity)}
