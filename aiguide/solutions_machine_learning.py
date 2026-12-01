"""Small helpers for the worked answers of Appendix E, part Machine Learning.

Everything else in those answers is computed by the chapters' own modules (learning_theory, linear_models,
evaluation, features, kernels, trees, probmodels, unsupervised, timeseries); only formulas that no chapter
module implements live here. Pure standard library.
"""
import math


def finite_class_epsilon(h_size: int, delta: float, n: int) -> float:
    """Deviation guaranteed by the finite-class bound with n examples: sqrt(ln(2|H|/delta) / (2n))."""
    return math.sqrt(math.log(2 * h_size / delta) / (2 * n))


def residuals(x: list[float], y: list[float], w: list[float]) -> list[float]:
    """y - (w[0] + w[1] x) for a simple linear fit."""
    return [t - (w[0] + w[1] * xi) for xi, t in zip(x, y)]


def normal_pdf(x: float, mean: float, var: float) -> float:
    return math.exp(-(x - mean) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)


def gmm_free_params(k: int, d: int) -> int:
    """Free parameters of a K-component Gaussian mixture with full covariances in d dimensions."""
    return k * d + k * d * (d + 1) // 2 + (k - 1)


def silhouette_point(point: float, own: list[float], other: list[float]) -> tuple[float, float, float]:
    """(a, b, s) of a 1-D point given its own cluster (which contains it) and the single other cluster."""
    a = sum(abs(point - q) for q in own if q != point) / (len(own) - 1)
    b = sum(abs(point - q) for q in other) / len(other)
    return a, b, (b - a) / max(a, b)


def ar1_forecast_variance(phi: float, sigma: float, h: float) -> float:
    """sigma^2 (1 - phi^(2h)) / (1 - phi^2); h = inf gives the limit; phi = 1 gives the random walk h sigma^2."""
    if phi == 1:
        return h * sigma ** 2
    if math.isinf(h):
        return sigma ** 2 / (1 - phi ** 2)
    return sigma ** 2 * (1 - phi ** (2 * h)) / (1 - phi ** 2)


# ---------------------------------------------------------------- helpers for the [N] answers
def logistic_gd(xs: list[float], ys: list[int], lr: float, steps: int, lam: float = 0.0,
                record: tuple[int, ...] = ()) -> dict[int, tuple[float, float, float, float]]:
    """Gradient descent on the average log loss + (lam/2) w^2 (intercept not penalized), from theta = 0.
    Returns {t: (b, w, log loss, penalized loss)} for every t in record."""
    from aiguide import linear_models as LM
    X = [[float(v)] for v in xs]
    th, out = [0.0, 0.0], {}
    for t in range(1, steps + 1):
        g = LM.logistic_grad(X, ys, th)
        g[1] += lam * th[1]
        th = [th[0] - lr * g[0], th[1] - lr * g[1]]
        if t in record:
            loss = LM.logistic_loss(X, ys, th)
            out[t] = (th[0], th[1], loss, loss + 0.5 * lam * th[1] ** 2)
    return out


def lasso_objective(x: list[float], y: list[float], b: float, w: float, lam: float) -> float:
    """(1/2) sum (y - b - w x)^2 + lam |w|."""
    return 0.5 * sum((t - b - w * v) ** 2 for v, t in zip(x, y)) + lam * abs(w)


def trapezoid_area(points: list[tuple[float, float]]) -> float:
    """Area under the polyline through (x, y) points sorted by x (straight segments)."""
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(points, points[1:]))


def beta_posterior_mean(a: float, b: float, k: int, n: int) -> float:
    """Mean of Beta(a + k, b + n - k)."""
    return (a + k) / (a + b + n)


def hyperplane_distance(w: list[float], b: float, x0: list[float]) -> float:
    return abs(sum(wi * xi for wi, xi in zip(w, x0)) + b) / math.sqrt(sum(wi * wi for wi in w))


def exp_loss_weights(F: list[float], y: list[int]) -> list[float]:
    """Normalized weights exp(-y_i F_i) / sum_j exp(-y_j F_j)."""
    e = [math.exp(-yi * fi) for fi, yi in zip(F, y)]
    s = sum(e)
    return [v / s for v in e]


def sse_1d(points: list[float]) -> float:
    m = sum(points) / len(points)
    return sum((p - m) ** 2 for p in points)


def ward_cost(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return len(a) * len(b) / (len(a) + len(b)) * (ma - mb) ** 2


def ses_weights(alpha: float, t: int) -> tuple[list[float], float]:
    """Weights alpha (1 - alpha)^j of y_{t-j}, j = 0..t-1, and the weight (1 - alpha)^t of l_0."""
    return [alpha * (1 - alpha) ** j for j in range(t)], (1 - alpha) ** t


def expected_pinball_exp1(a: float, q: float) -> float:
    """E[L_q(Y, a)] for Y ~ Exp(1), a >= 0: q e^{-a} + (1 - q)(a - 1 + e^{-a})."""
    return q * math.exp(-a) + (1 - q) * (a - 1 + math.exp(-a))


# ---------------------------------------------------------------- helpers for the [A] answers
# These need NumPy, pandas or scikit-learn and import them inside; the experiments are deterministic (seeds are
# arguments) and the tests cache the slow ones with aiguide.memo.
def p_erm_wrong_fast(n: int, p1: float = 0.3, eta1: float = 0.6) -> float:
    """Same value as learning_theory.p_erm_wrong (ERM over {1[x>=1], 1[x>=2]} prefers the worse rule), computed with
    binomial pmfs in O(n) instead of O(n^2) Python loops."""
    import numpy as np
    from scipy.stats import binom
    total = 0.0
    pk = binom.pmf(np.arange(n + 1), n, p1)
    for k in range(n + 1):
        j = np.arange(k + 1)
        pj = binom.pmf(j, k, eta1)
        total += pk[k] * (pj[k - j > j].sum() + 0.5 * pj[k - j == j].sum())
    return float(total)


def smallest_n_erm(target: float = 0.01, n_max: int = 2000) -> tuple[int, list[float]]:
    """Smallest n with P(ERM picks h') < target, and the probabilities for n = 0..n_found."""
    probs = []
    for n in range(n_max + 1):
        probs.append(p_erm_wrong_fast(n))
        if probs[-1] < target:
            return n, probs
    raise ValueError("not reached")


def ridge_bias_variance(degree: int = 14, lams=(1e-6, 1e-4, 1e-2, 1.0), n: int = 15, sigma: float = 0.3) -> dict:
    """Exact bias^2, variance and expected test error of a ridge polynomial fit in the fixed design of
    learning_theory.bias_variance (x_i equally spaced in [-1, 1], f = sin(pi x)). Ridge as in linear_models.ridge:
    sum of squared errors + lam ||w||^2, intercept not penalized. The fit is linear in y, y_hat = H y, so
    bias^2 = mean((H f - f)^2) and variance = sigma^2 tr(H H^T) / n, with no simulation."""
    import numpy as np
    x = np.linspace(-1, 1, n)
    f = np.sin(np.pi * x)
    P = np.vander(x, degree + 1, increasing=True)[:, 1:]
    Pc = P - P.mean(0)
    U, s, _ = np.linalg.svd(Pc, full_matrices=False)
    out = {}
    for lam in lams:
        H = np.full((n, n), 1 / n) + (U * (s ** 2 / (s ** 2 + lam))) @ U.T
        bias2 = float(np.mean((H @ f - f) ** 2))
        var = float(sigma ** 2 * np.trace(H @ H.T) / n)
        R = np.eye(n) - H
        train = float(np.mean((R @ f) ** 2) + sigma ** 2 * np.trace(R @ R.T) / n)
        out[lam] = {"bias2": bias2, "variance": var, "test_mse": sigma ** 2 + bias2 + var, "train_mse": train,
                    "dof": float(np.trace(H))}
    return out


def ridge_bias_variance_sim(degree: int, lam: float, n: int = 15, sigma: float = 0.3, reps: int = 500,
                            seed: int = 0) -> dict:
    """Monte Carlo version of ridge_bias_variance (same protocol as learning_theory.bias_variance)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, n)
    f = np.sin(np.pi * x)
    P = np.vander(x, degree + 1, increasing=True)[:, 1:]
    Pc = P - P.mean(0)
    preds = []
    for _ in range(reps):
        y = f + sigma * rng.standard_normal(n)
        w = np.linalg.solve(Pc.T @ Pc + lam * np.eye(degree), Pc.T @ (y - y.mean()))
        preds.append(y.mean() + Pc @ w)
    preds = np.array(preds)
    m = preds.mean(0)
    return {"bias2": float(np.mean((m - f) ** 2)), "variance": float(preds.var(0).mean())}


def gd_steps_to(x: list[float], y: list[float], lr: float, tol: float = 1e-6, max_steps: int = 100000) -> int | None:
    """Number of gradient-descent steps (linear_models.gd_mse protocol, from w = 0) until L(w_t) - L(w*) < tol;
    None if not reached in max_steps (or if the loss diverges)."""
    from aiguide import linear_models as LM
    X = [[v] for v in x]
    best = LM.mse(X, y, LM.ols(X, y))
    w, n = [0.0, 0.0], len(y)
    for t in range(max_steps + 1):
        loss = LM.mse(X, y, w)
        if loss - best < tol:
            return t
        if loss > 1e12:
            return None
        Xb = LM.add_bias(X)
        r = [p - v for p, v in zip(LM.matvec(Xb, w), y)]
        g = [2.0 / n * gi for gi in LM.at_vec(Xb, r)]
        w = [wi - lr * gi for wi, gi in zip(w, g)]
    return None


def hessian_eigs(x: list[float]) -> tuple[float, float]:
    """(lambda_max, lambda_min) of H = (2/n) X^T X for X = [1, x]."""
    n = len(x)
    a, b, c = 2.0, 2 * sum(x) / n, 2 * sum(v * v for v in x) / n
    tr, det = a + c, a * c - b * b
    disc = math.sqrt(tr * tr / 4 - det)
    return tr / 2 + disc, tr / 2 - disc


def standardize(x: list[float]) -> list[float]:
    """(x - mean) / std with the population standard deviation (so that the mean of z^2 is 1)."""
    n = len(x)
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / n)
    return [(v - m) / sd for v in x]


def ridge_penalized_intercept(x: list[float], y: list[float], lam: float) -> list[float]:
    """The colleague's version: solve (X^T X + lam I) theta = X^T y with X = [1, x], so the intercept is penalized."""
    from aiguide import linear_models as LM
    Xb = LM.add_bias([[v] for v in x])
    A = LM.gram(Xb)
    for j in range(len(A)):
        A[j][j] += lam
    return LM.solve(A, LM.at_vec(Xb, y))


def poly_degree_experiment(n: int = 30, n_val: int = 1000, sigma2: float = 0.04, degrees=range(1, 13),
                           lams=(1e-6, 1e-4, 1e-3, 1e-2, 1.0), seed: int = 0) -> dict:
    """y = sin(2 pi x) + N(0, sigma2), x ~ U(0, 1) for 30 training and 1000 validation points (one generator, seed
    fixed). Least-squares polynomials of each degree (monomial basis, lstsq), then ridge on x, ..., x^12 with the
    intercept unpenalized (linear_models.ridge convention). Returns train and validation MSE."""
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x) + math.sqrt(sigma2) * rng.standard_normal(n)
    xv = rng.uniform(0, 1, n_val)
    yv = np.sin(2 * np.pi * xv) + math.sqrt(sigma2) * rng.standard_normal(n_val)
    ols = {}
    for k in degrees:
        A = np.vander(x, k + 1, increasing=True)
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        ols[k] = (float(np.mean((A @ w - y) ** 2)),
                  float(np.mean((np.vander(xv, k + 1, increasing=True) @ w - yv) ** 2)))
    P, Pv = np.vander(x, 13, increasing=True)[:, 1:], np.vander(xv, 13, increasing=True)[:, 1:]
    mu = P.mean(0)
    U, s, Vt = np.linalg.svd(P - mu, full_matrices=False)
    ridge = {}
    for lam in lams:
        w = Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ (y - y.mean())))
        b = y.mean() - mu @ w
        ridge[lam] = (float(np.mean((P @ w + b - y) ** 2)), float(np.mean((Pv @ w + b - yv) ** 2)))
    return {"ols": ols, "ridge": ridge, "x": x.tolist(), "y": y.tolist()}


def undersampling_calibration(n_train: int = 100000, n_cal: int = 20000, n_test: int = 100000, seed: int = 0) -> dict:
    """Two Gaussian features, true P(y = 1 | x) = sigmoid(-5.3 + 1.5 x1 + 1.0 x2) (positive rate about 2%).
    Logistic regression (scikit-learn, C = 1e6) is trained after undersampling the negatives of the training set to
    1:1. On a test set at the true rate: ECE (10 bins, evaluation.ece) and Brier score of the raw probabilities, of the
    prior-shift correction (evaluation.prior_shift, with the training-set positive rate) and of Platt scaling on the
    logit of the raw probability, fitted on a calibration set at the true rate (evaluation.platt_fit)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from aiguide import evaluation as EV
    rng = np.random.default_rng(seed)

    def draw(m):
        X = rng.standard_normal((m, 2))
        p = 1 / (1 + np.exp(-(-5.3 + 1.5 * X[:, 0] + 1.0 * X[:, 1])))
        return X, (rng.random(m) < p).astype(int), p

    Xtr, ytr, _ = draw(n_train)
    Xca, yca, _ = draw(n_cal)
    Xte, yte, pte = draw(n_test)
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    keep = np.r_[pos, rng.choice(neg, len(pos), replace=False)]
    m = LogisticRegression(C=1e6, max_iter=1000).fit(Xtr[keep], ytr[keep])
    rate = float(ytr.mean())
    raw = m.predict_proba(Xte)[:, 1]
    shifted = np.array([EV.prior_shift(p, 0.5, rate) for p in raw])
    lg = lambda p: np.log(p / (1 - p))
    a, b = EV.platt_fit(lg(m.predict_proba(Xca)[:, 1]).tolist(), yca.tolist())
    platt = 1 / (1 + np.exp(-(a * lg(raw) + b)))
    out = {"train_rate": rate, "test_rate": float(yte.mean()), "n_balanced": int(len(keep)), "platt_ab": (a, b),
           "intercept": float(m.intercept_[0])}
    for name, p in (("raw", raw), ("prior_shift", shifted), ("platt", platt), ("oracle", pte)):
        out[name] = {"ece": EV.ece(yte.tolist(), p.tolist()), "brier": EV.brier(yte.tolist(), p.tolist()),
                     "mean": float(p.mean())}
    return out


def uplift_threshold(c: float, r: float, V: float) -> float:
    """Send the offer when p r V > c: threshold c / (r V) (above 1 means never send)."""
    return c / (r * V)


def offer_costs(p: float, c: float, r: float, V: float) -> tuple[float, float]:
    """Expected cost (send, do not send) for one customer with churn probability p."""
    return c + p * (1 - r) * V, p * V


IMPUTERS = {"mean": {"strategy": "mean", "add_indicator": False},
            "median": {"strategy": "median", "add_indicator": False},
            "zero": {"strategy": "constant", "fill_value": 0, "add_indicator": False},
            "median_indicator": {"strategy": "median", "add_indicator": True}}


def imputation_experiment(churn_missing: float = 0.30, seed: int = 0) -> dict:
    """Cross-validated AUC (features.cv_auc, stratified 5 folds) of the P01 pipeline (features.p01_pipeline, leak
    dropped) for four ways of filling days_since_login: as recorded, and after deleting values at random among the
    churners until a share `churn_missing` of churners has the value missing (informative missingness)."""
    import numpy as np
    from aiguide import datasets as ds, features as FE
    df = ds.to_dataframe(ds.p01_churn())
    out = {}
    for setting in ("original", "informative"):
        d = df.copy()
        if setting == "informative":
            rng = np.random.default_rng(seed)
            churners = np.flatnonzero(d["churn"].to_numpy() == 1)
            present = churners[~d["days_since_login"].isna().to_numpy()[churners]]
            target = int(round(churn_missing * len(churners)))
            already = len(churners) - len(present)
            drop = rng.choice(present, target - already, replace=False)
            d.loc[d.index[drop], "days_since_login"] = None
        miss = d["days_since_login"].isna().to_numpy()
        y = d["churn"]
        x = d.drop(columns=["churn", "customer_id"])
        row = {"missing_share": float(miss.mean()),
               "missing_share_churners": float(miss[y.to_numpy() == 1].mean()),
               "churn_if_missing": float(y[miss].mean()), "churn_if_present": float(y[~miss].mean()),
               "present_mean": float(d["days_since_login"].astype(float).mean()),
               "present_median": float(d["days_since_login"].astype(float).median())}
        for name, kw in IMPUTERS.items():
            p = FE.p01_pipeline(True)
            p.set_params(**{f"pre__num__impute__{k}": v for k, v in kw.items()})
            row[name] = FE.cv_auc(p, x, y)
        out[setting] = row
    return out


def power_transform_spend() -> dict:
    """Box-Cox and Yeo-Johnson (sklearn PowerTransformer, standardize=False) on monthly_spend of P01: estimated lambda
    and skewness (pandas, bias-corrected) after the transform, against the raw column and log(x)."""
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import PowerTransformer
    from aiguide import datasets as ds
    x = ds.to_dataframe(ds.p01_churn())["monthly_spend"].to_numpy(dtype=float).reshape(-1, 1)
    out = {"raw_skew": float(pd.Series(x[:, 0]).skew()), "log_skew": float(pd.Series(np.log(x[:, 0])).skew())}
    for method in ("box-cox", "yeo-johnson"):
        pt = PowerTransformer(method=method, standardize=False).fit(x)
        out[method] = {"lambda": float(pt.lambdas_[0]), "skew": float(pd.Series(pt.transform(x)[:, 0]).skew())}
    return out


def knn_unit_change(k: int = 15, n_train: int = 1000, n_test: int = 5000, scale: float = 1000.0, seed: int = 0) -> dict:
    """The setting of kernels.scaling_experiment: informative x1 and an irrelevant x2, both standard normal, k-NN after
    standardization with the training statistics. Test error (i) as validated; (ii) with the scaler fitted on training
    and test data together (the leaky protocol); (iii) in "deployment", where x2 arrives in a unit `scale` times larger
    but the stored scaler is reused."""
    import numpy as np
    from aiguide import kernels as KN
    rng = np.random.default_rng(seed)
    Xtr, ytr = KN.two_gaussians(n_train, seed=seed)
    Xte, yte = KN.two_gaussians(n_test, seed=seed + 1000)
    Xtr = np.c_[Xtr[:, 0], rng.normal(size=n_train)]
    Xte = np.c_[Xte[:, 0], rng.normal(size=n_test)]
    err = lambda A, B: float(np.mean(KN.knn_predict(A, ytr, B, k) != yte))
    mu, sd = Xtr.mean(0), Xtr.std(0)
    allX = np.r_[Xtr, Xte]
    mu2, sd2 = allX.mean(0), allX.std(0)
    shifted = Xte * np.array([1.0, scale])
    return {"validated": err((Xtr - mu) / sd, (Xte - mu) / sd),
            "global_scaler": err((Xtr - mu2) / sd2, (Xte - mu2) / sd2),
            "unit_change": err((Xtr - mu) / sd, (shifted - mu) / sd),
            "max_scaler_shift": float(np.max(np.abs(np.r_[mu - mu2, sd / sd2 - 1])))}


def svm_grid_cv(seeds: int = 5, Cs=(0.1, 1.0, 10.0, 100.0), gammas=(0.1, 1.0, 10.0, 100.0), n_train: int = 1000,
                n_test: int = 10000) -> dict:
    """5-fold CV (GridSearchCV, accuracy, StratifiedKFold without shuffling) of an RBF SVM on noisy XOR for each seed of
    kernels.xor_experiment; chosen (C, gamma), CV error, and test error on the same 10 000 test points."""
    import numpy as np
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVC
    from aiguide import kernels as KN
    rows = []
    for s in range(seeds):
        Xtr, ytr = KN.xor_data(n_train, seed=s)
        Xte, yte = KN.xor_data(n_test, seed=1000 + s)
        g = GridSearchCV(SVC(kernel="rbf"), {"C": list(Cs), "gamma": list(gammas)}, cv=5, n_jobs=1).fit(Xtr, ytr)
        rows.append({"C": g.best_params_["C"], "gamma": g.best_params_["gamma"], "cv_error": 1 - float(g.best_score_),
                     "test_error": float(np.mean(g.predict(Xte) != yte)),
                     "grid": {(p["C"], p["gamma"]): 1 - float(m) for p, m in
                              zip(g.cv_results_["params"], g.cv_results_["mean_test_score"])}})
    return {"rows": rows, "mean_test": float(np.mean([r["test_error"] for r in rows])),
            "mean_cv": float(np.mean([r["cv_error"] for r in rows]))}


def xor_sample_size(sizes=(400, 1000, 4000, 10000), seeds: int = 5, n_test: int = 10000) -> dict:
    """Test error of the degree-2 polynomial SVM and the RBF SVM (gamma 10), C = 1, on noisy XOR (Bayes error 0.10) by
    training size, mean over the seeds of kernels.xor_experiment (train seed s, test seed 1000 + s)."""
    import numpy as np
    from sklearn.svm import SVC
    from aiguide import kernels as KN
    out = {}
    for n in sizes:
        errs = {"poly2": [], "rbf10": []}
        for s in range(seeds):
            Xtr, ytr = KN.xor_data(n, seed=s)
            Xte, yte = KN.xor_data(n_test, seed=1000 + s)
            for name, m in (("poly2", SVC(kernel="poly", degree=2, coef0=1.0, gamma=1.0, C=1.0)),
                            ("rbf10", SVC(kernel="rbf", gamma=10.0, C=1.0))):
                errs[name].append(float(np.mean(m.fit(Xtr, ytr).predict(Xte) != yte)))
        out[n] = {k: float(np.mean(v)) for k, v in errs.items()}
    return out


def knn_xor(ks=(1, 5, 15, 51, 151), n_train: int = 1000, n_test: int = 5000, seeds: int = 10) -> dict:
    """kernels.knn_experiment repeated on noisy XOR: mean test error by k over 10 seeds."""
    import numpy as np
    from aiguide import kernels as KN
    rows = {k: [] for k in ks}
    for s in range(seeds):
        Xtr, ytr = KN.xor_data(n_train, seed=s)
        Xte, yte = KN.xor_data(n_test, seed=1000 + s)
        for k in ks:
            rows[k].append(float(np.mean(KN.knn_predict(Xtr, ytr, Xte, k) != yte)))
    return {k: float(np.mean(v)) for k, v in rows.items()}


def excess_error_slope(sizes, errors, bayes: float = 0.10) -> float:
    """Least-squares slope of log(error - bayes) against log(n): the empirical rate exponent."""
    import numpy as np
    return float(np.polyfit(np.log(sizes), np.log(np.asarray(errors) - bayes), 1)[0])


def importance_customer_id(seed: int = 0) -> dict:
    """trees.importance_with_noise with the numeric customer id (C00042 -> 42) in place of the noise column: impurity
    importance and rank of every column, and permutation importance (AUC, 10 repeats) on the held-out 30%. Then the
    5-fold CV AUC (200 trees) without the id, with the id, and with a uniform noise column instead, for leaves of at
    least 1 and 20 samples."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    from aiguide import datasets as ds, trees as TR
    x, y = TR.p01_xy()
    x = x.fillna(-1)
    x["customer_id"] = [int(r["customer_id"][1:]) for r in ds.p01_churn()]
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(xtr, ytr)
    perm = permutation_importance(rf, xte, yte, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1)
    imp = dict(zip(x.columns, rf.feature_importances_.tolist()))
    order = sorted(imp, key=imp.get, reverse=True)
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    base = x.drop(columns="customer_id")
    noise = base.assign(noise=np.random.default_rng(seed).random(len(x)))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    cv_auc = {}
    for leaf in (1, 20):
        for name, data in (("base", base), ("id", x), ("noise", noise)):
            m = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, random_state=seed, n_jobs=1)
            cv_auc[(name, leaf)] = float(cross_val_score(m, data, y, cv=cv, scoring="roc_auc").mean())
    return {"impurity": imp, "rank": {c: order.index(c) + 1 for c in order},
            "perm_mean": dict(zip(x.columns, perm.importances_mean.tolist())),
            "perm_std": dict(zip(x.columns, perm.importances_std.tolist())),
            "cv_auc": cv_auc,
            "id_auc_alone": float(roc_auc_score(y, x["customer_id"]))}


def boosting_early_stopping(lrs=(0.3, 0.1, 0.03), max_iter: int = 1500, seed: int = 0) -> dict:
    """HistGradientBoostingClassifier (default trees of 31 leaves) on trees.p01_nonlinear, split 60/20/20 (stratified,
    seed). Without early stopping, the validation AUC and log loss after every round (staged_predict_proba): the round
    with the best AUC, the round with the lowest log loss, and the test AUC there and after the last round. Then the
    built-in early stopping (early_stopping=True: log loss on an internal 10% split, 10 rounds of patience) and its
    number of rounds. The oracle (true probabilities) on the same rows is the ceiling."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split
    from aiguide import trees as TR
    x, y, p = TR.p01_nonlinear()
    y, p = np.asarray(y), np.asarray(p)
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    X = x.to_numpy(dtype=float)
    out = {"oracle_test": float(roc_auc_score(y[te], p[te])), "oracle_val": float(roc_auc_score(y[va], p[va])),
           "oracle_val_logloss": float(log_loss(y[va], p[va]))}
    for lr in lrs:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_iter=max_iter, early_stopping=False,
                                           random_state=seed).fit(X[tr], y[tr])
        qv = [q[:, 1] for q in m.staged_predict_proba(X[va])]
        qt = [q[:, 1] for q in m.staged_predict_proba(X[te])]
        auc = np.array([roc_auc_score(y[va], q) for q in qv])
        ll = np.array([log_loss(y[va], q) for q in qv])
        a, b = int(np.argmax(auc)) + 1, int(np.argmin(ll)) + 1
        es = HistGradientBoostingClassifier(learning_rate=lr, max_iter=max_iter, early_stopping=True,
                                            random_state=seed).fit(X[tr], y[tr])
        out[lr] = {"auc_round": a, "auc_best": float(auc[a - 1]), "ll_round": b, "ll_best": float(ll[b - 1]),
                   "val_auc_at_ll": float(auc[b - 1]), "test_auc_at_ll": float(roc_auc_score(y[te], qt[b - 1])),
                   "test_auc_at_auc": float(roc_auc_score(y[te], qt[a - 1])),
                   "val_auc_last": float(auc[-1]), "test_auc_last": float(roc_auc_score(y[te], qt[-1])),
                   "builtin_rounds": int(es.n_iter_),
                   "curve": [(t, round(float(auc[t - 1]), 3)) for t in (1, 10, 100, 1000, 1500) if t <= len(auc)]}
    return out

def forest_correlation(max_features=(1, 3, None), n_trees: int = 300, pairs: int = 2000, seed: int = 0) -> dict:
    """Random forests on P01 (trees.p01_xy, leak dropped, missing as -1; 6 features) trained on 70% (stratified, seed),
    for each max_features. Mean Pearson correlation between the class-1 probabilities of two distinct random trees on
    the held-out 30% (`pairs` random pairs), mean single-tree AUC there, out-of-bag AUC, and held-out AUC; the oracle
    AUC (true probabilities) on the training and held-out rows shows how hard each subset is."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from aiguide import trees as TR
    x, y = TR.p01_xy()
    x = x.fillna(-1).to_numpy(dtype=float)
    y = np.asarray(y)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    ptr, pte = train_test_split(np.asarray(TR.p01_true_probabilities()), test_size=0.3, stratify=y, random_state=seed)
    rng = np.random.default_rng(seed)
    out = {"n_features": x.shape[1], "oracle_train": float(roc_auc_score(ytr, ptr)),
           "oracle_test": float(roc_auc_score(yte, pte))}
    for mf in max_features:
        rf = RandomForestClassifier(n_estimators=n_trees, max_features=mf, oob_score=True, random_state=seed,
                                    n_jobs=1).fit(xtr, ytr)
        P = np.array([t.predict_proba(xte)[:, 1] for t in rf.estimators_])
        C = np.corrcoef(P)
        i = rng.integers(0, n_trees, pairs)
        j = (i + rng.integers(1, n_trees, pairs)) % n_trees
        out[mf if mf is not None else x.shape[1]] = {
            "rho": float(np.mean(C[i, j])), "tree_auc": float(np.mean([roc_auc_score(yte, q) for q in P])),
            "oob_auc": float(roc_auc_score(ytr, rf.oob_decision_function_[:, 1])),
            "test_auc": float(roc_auc_score(yte, rf.predict_proba(xte)[:, 1])),
            "tree_var": float(np.mean(P.var(axis=1)))}
    return out


def nb_confident_errors(n: int = 2000, n_test: int = 20000, seed: int = 0) -> dict:
    """The setting of probmodels.calibration_binary: Bernoulli Naive Bayes (alpha 1) with independent features
    (dup 0) and with copies of the first 5 features (dup 4). Share of test predictions with confidence above 0.99,
    error rate among them, and the same after isotonic calibration (CalibratedClassifierCV, 5 folds) of the dup 4 model;
    also Naive Bayes on the dup 4 data with the copies removed."""
    import numpy as np
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.naive_bayes import BernoulliNB
    from aiguide import probmodels as PM
    out = {}

    def summary(p, y):
        conf = np.maximum(p, 1 - p) > 0.99
        return {"share": float(conf.mean()), "error": float(np.mean((p[conf] > 0.5) != y[conf]))}

    for dup in (0, 4):
        X, y = PM.binary_classes(n, dup=dup, seed=seed)
        Xte, yte = PM.binary_classes(n_test, dup=dup, seed=seed + 1)
        out[dup] = summary(BernoulliNB(alpha=1.0).fit(X, y).predict_proba(Xte)[:, 1], yte)
        if dup:
            cal = CalibratedClassifierCV(BernoulliNB(alpha=1.0), method="isotonic", cv=5).fit(X, y)
            out["isotonic"] = summary(cal.predict_proba(Xte)[:, 1], yte)
            out["dedup"] = summary(BernoulliNB(alpha=1.0).fit(X[:, :50], y).predict_proba(Xte[:, :50])[:, 1], yte)
    return out


def em_from_kmeans(X, K: int = 3, iters: int = 300, tol: float = 1e-8, seed: int = 0):
    """EM (probmodels.e_step / m_step) started from a k-means partition (scikit-learn, 10 restarts): weights, means
    and covariances of the k-means clusters. Returns the log-likelihood trace."""
    import numpy as np
    from sklearn.cluster import KMeans
    from aiguide import probmodels as PM
    lab = KMeans(K, n_init=10, random_state=seed).fit_predict(X)
    r = np.eye(K)[lab]
    pi, mu, cov = PM.m_step(X, r)
    trace = []
    for _ in range(iters):
        r, ll = PM.e_step(X, pi, mu, cov)
        trace.append(ll)
        if len(trace) > 1 and trace[-1] - trace[-2] < tol:
            break
        pi, mu, cov = PM.m_step(X, r)
    return trace


def em_restarts(restarts: int = 100, n: int = 1000, seed: int = 0) -> dict:
    """Final log-likelihood of EM (K = 3) on the data of the BIC table (probmodels.sample_gmm(1000, 0)) from
    `restarts` random starts (probmodels.run_em, seeds 0..restarts-1) and from k-means."""
    import numpy as np
    from aiguide import probmodels as PM
    X, _ = PM.sample_gmm(n, seed)
    finals = np.array([PM.run_em(X, 3, seed=s)[3][-1] for s in range(restarts)])
    km = em_from_kmeans(X, 3, seed=seed)
    best = finals.max()
    levels = sorted({round(float(v), 1) for v in finals}, reverse=True)
    return {"finals": finals.tolist(), "best": float(best), "worst": float(finals.min()),
            "share_best": float(np.mean(finals > best - 1e-3)), "levels": levels,
            "counts": {lv: int(np.sum(np.round(finals, 1) == lv)) for lv in levels},
            "kmeans_ll": float(km[-1]), "kmeans_iters": len(km)}


def semi_supervised_nb(n_labeled: int = 20, n_unlabeled: int = 2000, alpha: float = 1.0, iters: int = 50,
                       seeds: int = 5, weights=(1.0, 0.1)) -> dict:
    """EM for multinomial Naive Bayes (Nigam et al. style) on the synthetic documents of probmodels.text_experiment:
    n_labeled documents per class (the same draws as the table, seed s*100 + n), n_unlabeled documents (half per
    class, labels hidden, seed 5000 + s), test set of the table. Start from the labeled-only model; E step: posterior
    of each unlabeled document; M step: counts of labeled documents plus `weight` times the expected counts of the
    unlabeled ones. Test error after convergence, mean over seeds, for each weight; and the labeled-only error."""
    import numpy as np
    from aiguide import probmodels as PM
    theta = PM.text_world()
    Xte, yte = PM.sample_docs(theta, 2500, seed=777)
    out = {"labeled_only": [], **{w: [] for w in weights}}

    def fit(X, R, prior_counts):
        counts = R.T @ X + alpha
        return np.log(prior_counts / prior_counts.sum()), np.log(counts / counts.sum(1, keepdims=True))

    def err(lp, ll):
        return float(np.mean(PM.nb_posterior(Xte, lp, ll).argmax(1) != yte))

    for s in range(seeds):
        X, y = PM.sample_docs(theta, n_labeled, seed=s * 100 + n_labeled)
        U, _ = PM.sample_docs(theta, n_unlabeled // 2, seed=5000 + s)
        RL = np.eye(2)[y]
        lp, ll = PM.nb_fit(X, y, alpha)
        out["labeled_only"].append(err(lp, ll))
        for w in weights:
            lpw, llw = lp, ll
            for _ in range(iters):
                RU = PM.nb_posterior(U, lpw, llw)
                Xall, Rall = np.r_[X, U], np.r_[RL, w * RU]
                lpw, llw = fit(Xall, Rall, Rall.sum(0))
            out[w].append(err(lpw, llw))
    return {k: float(np.mean(v)) for k, v in out.items()}


def knee_index(values) -> int:
    """Index of the point of a sorted curve farthest from the straight line through its first and last points."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    t = np.linspace(0, 1, len(v))
    u = (v - v[0]) / (v[-1] - v[0])
    return int(np.argmax(np.abs(t - u)))


def dbscan_knee(min_samples: int = 5, thin: int = 4, eps_grid=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4),
                seed: int = 0) -> dict:
    """k-distance plot for DBSCAN on the half-moons of unsupervised.shapes (600 points): distance of every point to its
    5th nearest neighbour other than itself, sorted; eps at the knee (knee_index) and DBSCAN (min_samples = 5) there.
    Then the same after keeping one point in `thin` of the second moon (seeded), with an eps sweep."""
    import numpy as np
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors
    from aiguide import unsupervised as US
    X, y = US.shapes()["moons"]
    rng = np.random.default_rng(seed)
    keep = np.r_[np.flatnonzero(y == 0), rng.choice(np.flatnonzero(y == 1), (y == 1).sum() // thin, replace=False)]
    out = {}
    for name, (A, b) in (("equal", (X, y)), ("thin", (X[keep], y[keep]))):
        d = NearestNeighbors(n_neighbors=min_samples + 1).fit(A).kneighbors(A)[0][:, min_samples]
        kd = np.sort(d)
        eps = float(kd[knee_index(kd)])
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(A)
        per = {c: float(np.median(d[b == c])) for c in (0, 1)}
        sweep = []
        for e in eps_grid:
            l = DBSCAN(eps=e, min_samples=min_samples).fit_predict(A)
            sweep.append((e, US.ari(l, b), int(len(set(l) - {-1})), float((l == -1).mean()),
                          float((l[b == 1] == -1).mean())))
        out[name] = {"n": int(len(A)), "eps": eps, "ari": US.ari(lab, b), "clusters": int(len(set(lab) - {-1})),
                     "noise": float((lab == -1).mean()), "median_kdist": per, "sweep": sweep,
                     "q": [round(float(np.quantile(kd, q)), 3) for q in (0.1, 0.5, 0.9, 0.99)]}
    return out


def pca_kmeans(rs=(2, 5, 10, 50), d: int = 50, noise: float = 1.0, seed: int = 0) -> dict:
    """The 8 planted clusters of unsupervised.init_experiment (blobs(seed=0)) placed in the first two of d dimensions,
    plus isotropic N(0, noise^2) in every dimension (seeded). ARI of k-means (scikit-learn, k = 8, 10 restarts) on the
    raw data, on the first r principal components, and on the two planted coordinates themselves (the best any
    projection can do); and the top sample eigenvalues."""
    import numpy as np
    from sklearn.cluster import KMeans
    from aiguide import unsupervised as US
    X2, y, _ = US.blobs(seed=0)
    rng = np.random.default_rng(seed)
    X = np.c_[X2, np.zeros((len(X2), d - 2))] + noise * rng.standard_normal((len(X2), d))
    km = lambda Z: US.ari(KMeans(8, n_init=10, random_state=seed).fit_predict(Z), y)
    Xc = X - X.mean(0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = s ** 2 / (len(X) - 1)
    out = {"raw": km(X), "plane": km(X[:, :2]), "eig": eig[:6].tolist(), "noise_dims_share": float(eig[2:].sum() / eig.sum())}
    for r in rs:
        out[r] = km(Xc @ Vt[:r].T)
    return out


def horizon_experiment(gaps=(1, 7, 14, 28), seed: int = 0) -> dict:
    """WAPE of g-days-ahead forecasts on the backtest of timeseries.backtest (4 origins, 28 test days each, 32 series):
    - direct: one Poisson gradient-boosting model per gap g (timeseries._features(d, gap=g), timeseries._gbm), trained
      on the days before the origin and applied to every test day with features known g days earlier;
    - recursive: the g = 1 model of the same fold, iterated: the forecast of each day becomes the lag of the next, from
      the origin t - g + 1 to the target t.
    Mean over the 4 folds of the per-fold WAPE, as in the backtest table."""
    import numpy as np
    from aiguide import timeseries as TS
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y, (S, T) = d["sales"].astype(float), d["sales"].shape
    H, start = TS.HORIZON, 120
    origins = [T - H * (TS.FOLDS - f) for f in range(TS.FOLDS)]
    F = {g: TS._features(d, gap=g) for g in sorted(set(gaps) | {1})}
    direct = {g: [] for g in gaps}
    recursive = {g: [] for g in gaps}
    for o in origins:
        test = slice(o, o + H)
        models = {}
        for g in F:
            models[g] = TS._gbm(F[g][:, start:o].reshape(-1, F[g].shape[2]), y[:, start:o].reshape(-1), seed=seed)
            if g in direct:
                p = models[g].predict(F[g][:, test].reshape(-1, F[g].shape[2])).reshape(S, H)
                direct[g].append(TS.wape(y[:, test], p))
        # recursive forecasts with the g = 1 model, from every origin o' whose 1..28-step paths reach the fold
        m1, F1 = models[1], F[1]
        starts = np.arange(o - H + 1, o + H)                       # first unknown day of each path
        W = np.repeat(y[None], len(starts), axis=0)
        fc = {g: np.full((S, H), np.nan) for g in gaps}
        for h in range(1, H + 1):
            t = starts + h - 1
            ok = t < T
            rows = []
            for j in np.flatnonzero(ok):
                w, tj = W[j], t[j]
                lags = {"lag1": w[:, tj - 1], "lag8": w[:, tj - 8], "lag22": w[:, tj - 22],
                        "mean7": w[:, tj - 7:tj].mean(1), "mean28": w[:, tj - 28:tj].mean(1)}
                X = F1[:, tj].copy()
                X[:, :5] = np.column_stack([lags[k] for k in sorted(lags)])
                rows.append(X)
            pred = m1.predict(np.concatenate(rows)).reshape(-1, S)
            for k, j in enumerate(np.flatnonzero(ok)):
                tj = t[j]
                W[j][:, tj] = pred[k]
                if h in fc and o <= tj < o + H:
                    fc[h][:, tj - o] = pred[k]
        for g in gaps:
            recursive[g].append(TS.wape(y[:, test], fc[g]))
    return {"direct": {g: float(np.mean(v)) for g, v in direct.items()},
            "recursive": {g: float(np.mean(v)) for g, v in recursive.items()}}


def interval_recalibration(seed: int = 0) -> dict:
    """Conformalized quantile regression on the quantile models of timeseries.interval_experiment. Two quantile models
    (q = 0.1, 0.9) trained on the days before the validation window (the 28 days before the test window) give the share
    of validation sales above the upper bound and below the lower bound. Each bound is then shifted by a constant:
    the upper bound by the 0.9 empirical quantile (numpy 'higher') of y - upper on the validation window, the lower by
    the 0.1 quantile ('lower') of y - lower, so that at most 10% of validation sales fall outside each side. The shifts
    are added to the bounds of the models of the table (trained up to the test window). Coverage on the test window,
    overall and on the 4 slow series, before and after; also with shifts computed on the slow series alone, and with
    the bounds rounded outwards to whole units (sales are counts)."""
    import numpy as np
    from aiguide import timeseries as TS
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y, (S, T) = d["sales"].astype(float), d["sales"].shape
    F = TS._features(d)
    H, start = TS.HORIZON, 120
    o = T - H
    val, te = slice(o - H, o), slice(o, T)
    flat = lambda a, sl: a[:, sl].reshape(-1, F.shape[2])
    slow = d["item"] == d["item"].max()

    def models(end):
        Xtr, ytr = flat(F, slice(start, end)), y[:, start:end].reshape(-1)
        return [TS._gbm(Xtr, ytr, loss="quantile", quantile=q, seed=seed) for q in (0.1, 0.9)]

    lo_e, hi_e = models(o - H)
    lv, hv = (m.predict(flat(F, val)).reshape(S, H) for m in (lo_e, hi_e))
    yv = y[:, val]
    lo_f, hi_f = models(o)
    lt, ht = (m.predict(flat(F, te)).reshape(S, H) for m in (lo_f, hi_f))
    yt = y[:, te]

    def shifts(mask):
        return (float(np.quantile((yv - lv)[mask], 0.1, method="lower")),
                float(np.quantile((yv - hv)[mask], 0.9, method="higher")))

    def cover(lo, hi):
        inside = (yt >= lo) & (yt <= hi)
        return {"coverage": float(inside.mean()), "coverage_slow": float(inside[slow].mean()),
                "below": float((yt < lo).mean()), "above": float((yt > hi).mean()), "width": float((hi - lo).mean())}

    dl, du = shifts(np.ones_like(yv, dtype=bool))
    sl, su = shifts(np.repeat(slow[:, None], H, axis=1))
    lo_g, hi_g = lt + dl, ht + du
    lo_g[slow], hi_g[slow] = lt[slow] + sl, ht[slow] + su
    return {"val_above": float((yv > hv).mean()), "val_below": float((yv < lv).mean()),
            "val_above_slow": float((yv > hv)[slow].mean()), "val_below_slow": float((yv < lv)[slow].mean()),
            "shift_lower": dl, "shift_upper": du, "shift_lower_slow": sl, "shift_upper_slow": su,
            "before": cover(lt, ht), "after": cover(lt + dl, ht + du), "after_by_group": cover(lo_g, hi_g),
            "before_rounded": cover(np.floor(lt), np.ceil(ht)),
            "after_rounded": cover(np.floor(lt + dl), np.ceil(ht + du))}


# ================================================================ [A] error analyses added in the second pass
# ---------------------------------------------- learning-framework:a1  leakage in a churn model
def churn_leak_experiment(customers: int = 3000, months: int = 4, seed: int = 0) -> dict:
    """Customer-month rows (one row per customer and month). A persistent customer propensity `risk` drives churn next
    month (strongly: the same customer tends to churn or not in every month). Features of the exercise: logins last
    month and days since the last call (both known at prediction time and only mildly informative), the customer id,
    the refunds paid NEXT month (larger when the customer cancels) and the satisfaction survey sent AFTER cancelling
    (missing unless the customer cancelled). Cross-validated AUC of a random forest (deep trees can memorize ids) for
    several feature sets and splits: random rows, whole customers (GroupKFold) and a time split (train on months
    0..months-2, test on the last month)."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, KFold
    rng = np.random.default_rng(seed)
    n = customers * months
    cid = np.repeat(np.arange(customers), months)
    month = np.tile(np.arange(months), customers)
    risk = np.repeat(rng.normal(0, 1, customers), months)
    logins = rng.poisson(np.exp(2.0 - 0.4 * risk)).astype(float)
    days_call = rng.exponential(30 * np.exp(-0.3 * risk))
    churn = rng.random(n) < 1 / (1 + np.exp(-(-1.0 + 4.0 * risk)))
    cols = {"logins": logins, "days_call": days_call, "cust_id": cid.astype(float),
            "refunds_next": np.where(churn, rng.gamma(2.0, 20.0, n), rng.gamma(2.0, 2.0, n)),
            "sat_after": np.where(churn, rng.normal(2.5, 1.0, n), np.nan)}

    def auc(names, splits):
        X = np.nan_to_num(np.column_stack([cols[c] for c in names]), nan=-1.0)
        score = np.full(n, np.nan)
        for tr, te in splits:
            m = RandomForestClassifier(100, min_samples_leaf=2, max_features=None, random_state=0).fit(X[tr], churn[tr])
            score[te] = m.predict_proba(X[te])[:, 1]
        keep = ~np.isnan(score)
        return float(roc_auc_score(churn[keep], score[keep]))

    rand = list(KFold(5, shuffle=True, random_state=seed).split(np.zeros(n)))
    group = list(GroupKFold(5).split(np.zeros(n), groups=cid))
    last = month == months - 1
    time_split = [(np.flatnonzero(~last), np.flatnonzero(last))]
    legit, ident, post = ["logins", "days_call"], ["cust_id"], ["refunds_next", "sat_after"]
    return {"churn_rate": float(churn.mean()), "rows": n,
            "all_random": auc(list(cols), rand), "post_alone": auc(post, rand),
            "id_random": auc(ident, rand), "id_group": auc(ident, group), "id_time": auc(ident, time_split),
            "legit_random": auc(legit, rand), "legit_group": auc(legit, group), "legit_time": auc(legit, time_split)}


# ---------------------------------------------- feature-engineering:a1  leaks in a model report
def leaky_feature_pipeline(n: int = 500, p: int = 1000, k: int = 30, seeds: int = 5) -> dict:
    """Pure noise: `n` customers with unique ids, `p` features independent of a 50/50 label. The report's pipeline:
    standardize all the data, replace the customer id by the churn rate of its id, keep the `k` features most
    correlated with the label, then 5-fold cross-validate a logistic regression. Cross-validated AUC (mean and standard
    deviation over `seeds` datasets) with every leak alone, with all three together and with the correct pipeline
    (every step fitted inside the training folds; an unseen id falls back to the training mean)."""
    import numpy as np
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def one(seed):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, p))
        y = (rng.random(n) < 0.5).astype(int)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)

        def auc(Z):
            s = cross_val_predict(LogisticRegression(max_iter=2000), Z, y, cv=cv, method="predict_proba")[:, 1]
            return float(roc_auc_score(y, s))

        def top_k(Z):
            corr = np.abs(((Z - Z.mean(0)) * (y[:, None] - y.mean())).sum(0)) / (Z.std(0) * y.std() * len(y) + 1e-12)
            return Z[:, np.argsort(corr)[-k:]]

        enc = y.astype(float)[:, None]                    # churn rate of a unique id = its own label
        scaled = (X - X.mean(0)) / X.std(0)               # statistics from all rows
        ok = np.zeros(n)
        for tr, te in cv.split(X, y):                     # the correct pipeline: everything inside the fold
            pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(max_iter=2000))
            ok[te] = pipe.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return {"all_leaks": auc(np.hstack([top_k(scaled), enc])), "encoding_only": auc(np.hstack([X[:, :k], enc])),
                "selection_only": auc(top_k(X)), "scaling_only": auc(scaled[:, :k]),
                "correct": float(roc_auc_score(y, ok))}

    runs = [one(s) for s in range(seeds)]
    return {key: {"mean": float(np.mean([r[key] for r in runs])), "sd": float(np.std([r[key] for r in runs], ddof=1))}
            for key in runs[0]}


# ---------------------------------------------- model-evaluation:a1  a leaky evaluation procedure
def smote(X, y, k: int = 5, ratio: float = 1.0, seed: int = 0):
    """SMOTE for a binary label: new positives x + u (x_nn - x), u ~ U(0, 1), x_nn one of the k nearest positive
    neighbours of x, until positives are `ratio` times the negatives."""
    import numpy as np
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    pos = X[y == 1]
    need = int(ratio * (y == 0).sum()) - len(pos)
    if need <= 0 or len(pos) < 2:
        return X, y
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(pos))).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
    i = rng.integers(0, len(pos), need)
    j = nn[i, rng.integers(0, nn.shape[1], need)]
    new = pos[i] + rng.random((need, 1)) * (pos[j] - pos[i])
    return np.vstack([X, new]), np.r_[y, np.ones(need, int)]


def leaky_evaluation(n: int = 1000, p: int = 10, rate: float = 0.10, configs: int = 200, seed: int = 0) -> dict:
    """The colleague's procedure on data with NO signal (random label, base rate `rate`): SMOTE on all the data, split,
    random search over `configs` k-NN configurations with 5-fold CV, best threshold chosen on the test set, F1 on the
    test set. Against the correct procedure: split first, SMOTE only inside the training folds, threshold chosen on
    out-of-fold training predictions, the real test set used once. Also each leak alone, the optimism of picking the
    best of `configs` CV scores, and the F1 of 'flag everyone'."""
    import numpy as np
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    y = (rng.random(n) < rate).astype(int)
    cfgs = [(int(rng.integers(1, 26)), str(rng.choice(["uniform", "distance"]))) for _ in range(configs)]

    def proba(cfg, Xt, yt, Xv):
        return KNeighborsClassifier(cfg[0], weights=cfg[1]).fit(Xt, yt).predict_proba(Xv)[:, 1]

    def best_f1(yv, s):
        ts = np.unique(s)
        f = [f1_score(yv, s >= t, zero_division=0) for t in ts]
        return float(max(f)), float(ts[int(np.argmax(f))])

    def cv_scores(Xt, yt, inside: bool):
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xt, yt))
        res, oof = [], []
        for ci, cfg in enumerate(cfgs):
            f1s, pred = [], np.zeros(len(yt))
            for fi, (a, b) in enumerate(folds):
                Xa, ya = smote(Xt[a], yt[a], seed=seed + fi) if inside else (Xt[a], yt[a])
                pred[b] = proba(cfg, Xa, ya, Xt[b])
                f1s.append(f1_score(yt[b], pred[b] >= 0.5, zero_division=0))
            res.append(float(np.mean(f1s)))
            oof.append(pred)
        return np.array(res), oof

    out = {"base_rate": float(y.mean()), "flag_everyone": float(2 * y.mean() / (1 + y.mean()))}
    # leaky: SMOTE on everything, then split
    Xs, ys = smote(X, y, seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=seed)
    cv, _ = cv_scores(Xtr, ytr, inside=False)
    best = int(np.argmax(cv))
    s = proba(cfgs[best], Xtr, ytr, Xte)
    out["leaky"] = {"cv_best": float(cv.max()), "cv_mean": float(cv.mean()), "test_f1": best_f1(yte, s)[0],
                    "test_f1_at_half": float(f1_score(yte, s >= 0.5, zero_division=0)), "test_positive_share": float(yte.mean())}
    # SMOTE before the split alone (fixed config, threshold 0.5)
    out["smote_first_only"] = out["leaky"]["test_f1_at_half"] if cfgs[best] == (5, "uniform") else float(
        f1_score(yte, proba((5, "uniform"), Xtr, ytr, Xte) >= 0.5, zero_division=0))
    # correct: split first, SMOTE inside the folds
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    cv, oof = cv_scores(Xtr, ytr, inside=True)
    best = int(np.argmax(cv))
    thr = best_f1(ytr, oof[best])[1]
    Xa, ya = smote(Xtr, ytr, seed=seed)
    s = proba(cfgs[best], Xa, ya, Xte)
    out["correct"] = {"cv_best": float(cv.max()), "cv_mean": float(cv.mean()), "threshold": thr,
                      "test_f1": float(f1_score(yte, s >= thr, zero_division=0)), "test_positives": int(yte.sum()),
                      "test_f1_threshold_on_test": best_f1(yte, s)[0]}
    return out


# ---------------------------------------------- unsupervised:a1  reading a t-SNE picture
def tsne_report_check(perplexities=(5, 30, 100), seed: int = 0) -> dict:
    """The chapter's three Gaussian clusters (A tight, B loose, C far away), measured in the original space and on the
    t-SNE picture at several perplexities: ratio of spreads (B over A), ratio of distances (A to C over A to B), and the
    share of each cluster's points whose 10 nearest neighbours (original space) are still among its 10 nearest on the
    picture (local structure that t-SNE does keep)."""
    import numpy as np
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    d, n = 10, 150
    cA, cB, cC = np.zeros(d), np.r_[10.0, np.zeros(d - 1)], np.r_[0.0, 100.0, np.zeros(d - 2)]
    X = np.vstack([cA + 0.2 * rng.standard_normal((n, d)), cB + 2.0 * rng.standard_normal((n, d)),
                   cC + 1.0 * rng.standard_normal((n, d))])

    def stats(Z):
        parts = [Z[:n], Z[n:2 * n], Z[2 * n:]]
        sp = [float(np.sqrt(((q - q.mean(0)) ** 2).sum(1).mean())) for q in parts]
        m = [q.mean(0) for q in parts]
        return {"spread_B_over_A": sp[1] / sp[0],
                "dist_AC_over_AB": float(np.linalg.norm(m[0] - m[2]) / np.linalg.norm(m[0] - m[1]))}

    def nn_overlap(Z):
        a = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X, return_distance=False)[:, 1:]
        b = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
        return float(np.mean([len(set(a[i]) & set(b[i])) / 10 for i in range(len(X))]))

    out = {"original": stats(X)}
    for perp in perplexities:
        Y = TSNE(n_components=2, perplexity=perp, random_state=seed, init="pca").fit_transform(X)
        out[perp] = {**stats(Y), "neighbour_overlap": nn_overlap(Y)}
    return out


# ---------------------------------------------- time-series:a1  a forecast that is 'too good'
def random_cv_forecast_report(seed: int = 0) -> dict:
    """P02 with the gradient-boosting model of the chapter. The report's evaluation: 5-fold CV over randomly chosen
    (series, day) rows, features known one day ahead and a 7-day mean that includes the day itself. Against: the same
    random CV without the leaking mean, the chapter's rolling-origin backtest (4 origins, 28 days, features known
    28 days ahead), and the oracle (true expected demand) on the same rows."""
    import numpy as np
    from sklearn.model_selection import KFold
    from aiguide import timeseries as T
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y = d["sales"].astype(float)
    S_, T_ = y.shape
    start = 120

    def random_cv(leak: bool) -> float:
        F = T._features(d, gap=1, leak=leak)[:, start:]
        X = F.reshape(-1, F.shape[2])
        t = y[:, start:].reshape(-1)
        pred = np.zeros_like(t)
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            pred[te] = T._gbm(X[tr], t[tr], seed=seed).predict(X[te])
        return T.wape(t, pred)

    bt = T.backtest(seed)
    return {"random_leak": random_cv(True), "random_clean": random_cv(False),
            "rolling_gbm": bt["global_gbm"]["wape"], "rolling_oracle": bt["oracle"]["wape"],
            "oracle_all_rows": T.wape(y[:, start:], d["mean"][:, start:])}
