"""Model interpretability and uncertainty quantification (chapter: Model Interpretability and Uncertainty Quantification).

Every explanation is checked against a known answer: the P01 customers are generated from a logistic model with known
coefficients (aiguide.datasets.p01_churn), Shapley values of a linear model have a closed form, a function with a known
gradient tests LIME, integrated gradients must add up to the change in output, and split conformal prediction has a
finite-sample coverage guarantee. No explanation library is used. Requires numpy, scikit-learn and torch.
"""
import itertools
import math

import numpy as np


# ---------------------------------------------- listings
def permutation_importance(predict, X, y, score, rng, repeats=5):
    """Drop in score when one column is shuffled, breaking its
    link with the target while keeping its distribution."""
    base = score(y, predict(X))
    out = []
    for j in range(X.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - score(y, predict(Xp)))
        out.append(float(np.mean(drops)))
    return out


def shapley(f, x, background):
    """Exact (interventional) Shapley values of f at x: features
    outside the coalition S take their values from background."""
    d = len(x)

    def v(S):
        Z = background.copy()
        Z[:, list(S)] = x[list(S)]
        return f(Z).mean()
    phi = np.zeros(d)
    for j in range(d):
        rest = [k for k in range(d) if k != j]
        for r in range(d):
            w = 1 / (d * math.comb(d - 1, r))
            for S in itertools.combinations(rest, r):
                phi[j] += w * (v(S + (j,)) - v(S))
    return phi


def lime(f, x, width, rng, n=1000, scale=1.0):
    """LIME for tabular data: perturb x, weight samples by an
    exponential kernel of the distance, fit a weighted linear
    model; its slopes are the explanation."""
    Z = x + scale * rng.standard_normal((n, len(x)))
    w = np.exp(-((Z - x) ** 2).sum(1) / width ** 2)
    A = np.column_stack([np.ones(n), Z - x]) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A, f(Z) * np.sqrt(w), rcond=None)
    return coef[1:]


def integrated_gradients(model, x, baseline, steps=50):
    """Path integral of the gradient from baseline to x
    (midpoint rule); the attributions add up to
    f(x) - f(baseline) as steps grows."""
    import torch
    a = (torch.arange(steps) + 0.5) / steps
    path = baseline + a[:, None] * (x - baseline)
    path.requires_grad_(True)
    model(path).sum().backward()
    return (x - baseline) * path.grad.mean(dim=0)


def conformal_quantile(scores, alpha):
    """Split conformal: the ceil((n+1)(1-alpha))-th smallest
    calibration score."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(scores)[k - 1]


# ---------------------------------------------- P01 data with the generator's truth
FEATURES = ["tenure", "calls", "plan", "login", "log_spend", "highlands", "retention_offer"]
TRUE_COEF = {"tenure": -0.04, "calls": 0.35, "plan": -0.5, "login": 0.03, "log_spend": 0.0, "highlands": 0.4}


def p01_matrix():
    """P01 as a numeric matrix: days_since_login is filled with 30 when missing, exactly as the generator's logit
    does; retention_offer is the leak column (recorded after the customer asks to cancel)."""
    from aiguide.datasets import PLANS, p01_churn
    rows = p01_churn()
    X = np.array([[r["tenure_months"], r["support_calls_90d"], PLANS.index(r["plan"]),
                   r["days_since_login"] if r["days_since_login"] is not None else 30, math.log(r["monthly_spend"]),
                   float(r["region"] == "highlands"), r["retention_offer"]] for r in rows], float)
    y = np.array([r["churn"] for r in rows])
    return X, y


def true_logit(X):
    return -1.2 + sum(c * X[:, FEATURES.index(k)] for k, c in TRUE_COEF.items())


def split(n, seed=0, frac=0.7):
    idx = np.random.default_rng(seed).permutation(n)
    k = int(frac * n)
    return idx[:k], idx[k:]


# ---------------------------------------------- 2.1 permutation importance and partial dependence
def importance_experiment(seed: int = 0) -> dict:
    """Permutation importance (drop in test AUC, 10 repeats) of a gradient-boosting model trained WITH the leak column
    and of one trained without it, against the true importance |coef| * sd(feature) of the generator."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    X, y = p01_matrix()
    tr, te = split(len(y), seed)
    out = {"true": {k: abs(c) * float(X[:, FEATURES.index(k)].std()) for k, c in TRUE_COEF.items()}}
    for name, cols in (("with_leak", list(range(7))), ("without_leak", list(range(6)))):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(X[tr][:, cols], y[tr])
        pred = lambda Z: m.predict_proba(Z)[:, 1]
        imp = permutation_importance(pred, X[te][:, cols], y[te], roc_auc_score, np.random.default_rng(seed), repeats=10)
        out[name] = {"auc": float(roc_auc_score(y[te], pred(X[te][:, cols]))),
                     "importance": {FEATURES[c]: v for c, v in zip(cols, imp)}}
    out["oracle_auc"] = float(roc_auc_score(y[te], true_logit(X[te])))
    return out


def pdp_experiment(grid=(1, 6, 12, 18, 24, 36, 48, 60, 72), seed: int = 0) -> dict:
    """Partial dependence of the churn probability on tenure: the gradient-boosting model (no leak column) against the
    truth, i.e. the generator's probability averaged over the other features of the test customers."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = p01_matrix()
    X = X[:, :6]
    tr, te = split(len(y), seed)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(X[tr], y[tr])
    model, truth = [], []
    for g in grid:
        Z = X[te].copy()
        Z[:, 0] = g
        model.append(float(m.predict_proba(Z)[:, 1].mean()))
        truth.append(float((1 / (1 + np.exp(-true_logit(np.column_stack([Z, np.zeros(len(Z))]))))).mean()))
    share_over_36 = float((X[:, 0] > 36).mean())
    return {"grid": list(grid), "model": model, "truth": truth, "share_over_36": share_over_36}


def correlated_experiment(n: int = 5000, seed: int = 0) -> dict:
    """y = x1 + x3 + noise, x2 = x1 + 0.1 noise. Two linear models of equal accuracy, one on (x1, x3), one on (x2, x3),
    give opposite importance to x1 and x2 (Rashomon). Permuting x1 creates points far from the data: share with
    |x1 - x2| > 0.5, against none in the data."""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = x1 + 0.1 * rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = x1 + x3 + 0.5 * rng.standard_normal(n)
    out = {"corr": float(np.corrcoef(x1, x2)[0, 1])}
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    half = n // 2
    for name, cols in (("A", (x1, x3)), ("B", (x2, x3))):
        Xf = np.column_stack(cols)
        m = LinearRegression().fit(Xf[:half], y[:half])
        out[name] = {"r2": float(r2_score(y[half:], m.predict(Xf[half:]))), "coef": m.coef_.tolist()}
    xp = rng.permutation(x1)
    out["off_manifold_data"] = float((np.abs(x1 - x2) > 0.5).mean())
    out["off_manifold_permuted"] = float((np.abs(xp - x2) > 0.5).mean())
    return out


# ---------------------------------------------- 2.2 SHAP and LIME
def shapley_example():
    """Worked example: f(x) = 2 x1 + x2 + x1 x2, baseline (0, 0), explained point (1, 2)."""
    f = lambda Z: 2 * Z[:, 0] + Z[:, 1] + Z[:, 0] * Z[:, 1]
    return shapley(f, np.array([1.0, 2.0]), np.zeros((1, 2))).tolist()


def linear_shap_check(n_background: int = 200, seed: int = 0) -> dict:
    """Logistic regression on the 6 legitimate P01 features: exact Shapley values of its logit equal
    w_j (x_j - mean_j over the background), and they add up to f(x) - mean f(background)."""
    from sklearn.linear_model import LogisticRegression
    X, y = p01_matrix()
    X = X[:, :6]
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    m = LogisticRegression(max_iter=1000).fit(Xs, y)
    f = lambda Z: Z @ m.coef_[0] + m.intercept_[0]
    bg = Xs[np.random.default_rng(seed).choice(len(Xs), n_background, replace=False)]
    x = Xs[0]
    phi = shapley(f, x, bg)
    closed = m.coef_[0] * (x - bg.mean(0))
    return {"max_diff": float(np.abs(phi - closed).max()), "sum": float(phi.sum()), "gap": float(f(x[None])[0] - f(bg).mean()),
            "coef_logit_units": (m.coef_[0] / sd).tolist()}


def customer_explanation(customer: int = 0, n_background: int = 200, seed: int = 0) -> dict:
    """SHAP explanation (log-odds scale) of the gradient-boosting model for one customer, against the generator's own
    contributions coef_j (x_j - mean_j)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = p01_matrix()
    X = X[:, :6]
    tr, te = split(len(y), seed)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(X[tr], y[tr])
    f = lambda Z: m.decision_function(Z)
    bg = X[tr][np.random.default_rng(seed).choice(len(tr), n_background, replace=False)]
    x = X[te][customer]
    phi = shapley(f, x, bg)
    truth = [TRUE_COEF[k] * (x[j] - bg[:, j].mean()) for j, k in enumerate(FEATURES[:6])]
    return {"x": x.tolist(), "phi": phi.tolist(), "truth": truth, "fx": float(f(x[None])[0]), "base": float(f(bg).mean())}


def lime_experiment(widths=(0.1, 0.3, 1.0, 3.0), seeds=range(10)) -> dict:
    """f(x) = sin(3 x1) + x2^2 at x0 = (0.5, 0.5), true gradient (3 cos 1.5, 1). LIME slopes (perturbation scale 1, 1000
    samples) by kernel width: mean and standard deviation over 10 seeds."""
    f = lambda Z: np.sin(3 * Z[:, 0]) + Z[:, 1] ** 2
    x0 = np.array([0.5, 0.5])
    out = {"true": [3 * math.cos(1.5), 1.0]}
    for w in widths:
        coefs = np.array([lime(f, x0, w, np.random.default_rng(s)) for s in seeds])
        out[w] = {"mean": coefs.mean(0).tolist(), "sd": coefs.std(0).tolist()}
    return out


# ---------------------------------------------- 3. neural networks
def relu_example() -> dict:
    """The sensitivity failure of plain gradients: f(x) = 1 - ReLU(1 - x), x = 2, baseline 0. f changes by 1 but the
    gradient at x is 0; integrated gradients attribute exactly 1."""
    import torch
    f = lambda z: 1 - torch.relu(1 - z).sum(dim=-1)
    x = torch.tensor([[2.0]], requires_grad=True)
    f(x).sum().backward()
    ig = integrated_gradients(f, torch.tensor([2.0]), torch.tensor([0.0]), steps=100)
    return {"grad": float(x.grad[0, 0]), "ig": float(ig[0]), "change": float(f(torch.tensor([[2.0]]))[0] - f(torch.tensor([[0.0]]))[0])}


def completeness_experiment(steps=(5, 20, 100, 500), seed: int = 0) -> dict:
    """A random 2-layer tanh network on 10 inputs: |sum of integrated-gradients attributions - (f(x) - f(0))|, by number
    of steps (midpoint rule)."""
    import torch
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(10, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    f = lambda z: net(z).squeeze(-1)
    x, b = torch.randn(10), torch.zeros(10)
    gap = float(f(x[None])[0] - f(b[None])[0])
    return {"gap": gap, "errors": {s: abs(float(integrated_gradients(f, x, b, s).sum()) - gap) for s in steps}}


# ---------------------------------------------- 4. uncertainty: split conformal prediction
def hetero_data(n, rng):
    x = rng.uniform(-2, 2, n)
    y = x + (0.2 + np.abs(x)) * rng.standard_normal(n)
    return x, y


def conformal_experiment(alpha: float = 0.1, reps: int = 200, n_cal: int = 500, seed: int = 0) -> dict:
    """y = x + (0.2 + |x|) eps. Point model fitted once; over `reps` fresh calibration/test draws, compare the 90%
    Gaussian interval (training residual sd), split conformal with |residual| scores, and conformalized quantile
    regression (gradient boosting q = 0.05, 0.95). Mean coverage, coverage where |x| > 1.5 and where |x| < 0.5, mean
    width."""
    from sklearn.ensemble import GradientBoostingRegressor
    rng = np.random.default_rng(seed)
    xtr, ytr = hetero_data(2000, rng)
    point = np.polyfit(xtr, ytr, 1)
    sd = float(np.std(ytr - np.polyval(point, xtr), ddof=2))
    qlo = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2, n_estimators=150, max_depth=2, random_state=seed)
    qhi = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha / 2, n_estimators=150, max_depth=2, random_state=seed)
    qlo.fit(xtr[:, None], ytr)
    qhi.fit(xtr[:, None], ytr)
    z = 1.6449
    res = {k: {"cov": [], "hi": [], "lo": [], "width": [], "bins": []} for k in ("gaussian", "conformal", "cqr")}
    edges = (0.0, 0.5, 1.0, 1.5, 2.0)
    for _ in range(reps):
        xc, yc = hetero_data(n_cal, rng)
        xt, yt = hetero_data(2000, rng)
        pc, pt = np.polyval(point, xc), np.polyval(point, xt)
        q = conformal_quantile(np.abs(yc - pc), alpha)
        lc, hc = qlo.predict(xc[:, None]), qhi.predict(xc[:, None])
        qq = conformal_quantile(np.maximum(lc - yc, yc - hc), alpha)
        bands = {"gaussian": (pt - z * sd, pt + z * sd), "conformal": (pt - q, pt + q),
                 "cqr": (qlo.predict(xt[:, None]) - qq, qhi.predict(xt[:, None]) + qq)}
        for k, (lo, hi) in bands.items():
            inside = (yt >= lo) & (yt <= hi)
            res[k]["cov"].append(inside.mean())
            res[k]["hi"].append(inside[np.abs(xt) > 1.5].mean())
            res[k]["lo"].append(inside[np.abs(xt) < 0.5].mean())
            res[k]["width"].append((hi - lo).mean())
            res[k]["bins"].append([inside[(np.abs(xt) >= a) & (np.abs(xt) < b)].mean() for a, b in zip(edges, edges[1:])])
    out = {k: {m: (np.mean(v, axis=0).tolist() if m == "bins" else float(np.mean(v))) for m, v in r.items()}
           for k, r in res.items()}
    out["bound"] = 1 - alpha + 1 / (n_cal + 1)
    out["min_cov_conformal"] = float(np.min(res["conformal"]["cov"]))
    return out


# ---------------------------------------------- figure coordinates
def pdp_points() -> dict:
    """Figure: partial dependence on tenure, model and truth (3 decimals)."""
    r = pdp_experiment()
    return {k: [(g, round(v, 3)) for g, v in zip(r["grid"], r[k])] for k in ("model", "truth")}


def coverage_bins() -> dict:
    """Figure: 90% interval coverage by |x| bin (bin centres 0.25 ... 1.75), split conformal and CQR (3 decimals)."""
    r = conformal_experiment()
    centres = (0.25, 0.75, 1.25, 1.75)
    return {k: [(c, round(v, 3)) for c, v in zip(centres, r[k]["bins"])] for k in ("conformal", "cqr")}
