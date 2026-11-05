"""Time series forecasting (chapter: Time Series Forecasting).

Every experiment has a known answer: random walks and AR(1) processes with known parameters, and the P02 demand data
(aiguide.datasets.p02_demand), generated from a known model whose expected value and negative binomial quantiles give an
oracle forecast. No forecasting library is used: exponential smoothing and autoregression are written out with NumPy
and SciPy; the global model is scikit-learn's HistGradientBoostingRegressor. Requires numpy, scipy and scikit-learn.
"""
import numpy as np


# ---------------------------------------------- listings
def ses(y, alpha, level0=None):
    """Simple exponential smoothing: one-step forecasts
    yhat[t] = level after seeing y[0..t-1]."""
    level = y[0] if level0 is None else level0
    yhat = np.empty(len(y))
    for t, v in enumerate(y):
        yhat[t] = level
        level = alpha * v + (1 - alpha) * level
    return yhat, level      # level = forecast for every t >= n


def holt_winters(y, alpha, beta, gamma, m):
    """Additive Holt-Winters: level, trend and m seasonal terms.
    Returns one-step forecasts and a function giving h-step ones."""
    level = y[:m].mean()
    trend = (y[m:2 * m].mean() - y[:m].mean()) / m
    season = list(y[:m] - level)
    yhat = np.empty(len(y))
    for t, v in enumerate(y):
        s = season[t % m]
        yhat[t] = level + trend + s
        prev = level
        level = alpha * (v - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
        season[t % m] = gamma * (v - level) + (1 - gamma) * s
    n = len(y)
    return yhat, lambda h: level + h * trend + season[(n + h - 1) % m]


def ar_fit(y, p):
    """AR(p) with intercept by least squares: y[t] = c +
    phi[0] y[t-1] + ... + phi[p-1] y[t-p] + e[t]."""
    n = len(y)
    X = np.column_stack([np.ones(n - p)] +
                        [y[p - k:n - k] for k in range(1, p + 1)])
    coef, *_ = np.linalg.lstsq(X, y[p:], rcond=None)
    resid = y[p:] - X @ coef
    return coef[0], coef[1:], resid.std(ddof=p + 1)


def lag_features(y, origin_gap, lags=(0, 7, 21), windows=(7, 28)):
    """Features for predicting y[t] known `origin_gap` days
    earlier: lags and rolling means of y up to t - origin_gap."""
    cols = {}
    past = np.r_[np.full(origin_gap, np.nan), y[:len(y) - origin_gap]]
    for k in lags:
        cols[f"lag{origin_gap + k}"] = np.r_[np.full(k, np.nan),
                                              past[:len(y) - k]]
    for w in windows:
        c = np.convolve(np.nan_to_num(past), np.ones(w), "full")
        cols[f"mean{w}"] = c[:len(y)] / w
    return cols


def mase(y, yhat, y_train, m=1):
    """Mean absolute scaled error: MAE of the forecast divided by
    the in-sample MAE of the (seasonal) naive forecast."""
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return np.mean(np.abs(y - yhat)) / scale


def pinball(y, q_pred, q):
    """Quantile (pinball) loss of the q-quantile forecast."""
    d = y - q_pred
    return np.mean(np.maximum(q * d, (q - 1) * d))


# ---------------------------------------------- helpers
def wape(y, yhat) -> float:
    return float(np.abs(y - yhat).sum() / np.abs(y).sum())


def acf(y, k: int) -> float:
    y = np.asarray(y, float) - np.mean(y)
    return float((y[k:] * y[:len(y) - k]).sum() / (y * y).sum())


def fit_holt_winters(y, m: int = 7):
    """Smoothing parameters minimizing the one-step squared error (Nelder-Mead on a logistic scale)."""
    from scipy.optimize import minimize

    def sse(z):
        a, b, g = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        yhat, _ = holt_winters(y, a, b, g, m)
        return float(((y[2 * m:] - yhat[2 * m:]) ** 2).sum())
    best = min((minimize(sse, z0, method="Nelder-Mead", options={"maxiter": 200, "xatol": 1e-3, "fatol": 1e-3})
                for z0 in ([-2, -4, -2], [0, -3, -1])), key=lambda r: r.fun)
    return tuple(float(v) for v in 1 / (1 + np.exp(-best.x)))


# ---------------------------------------------- 1. properties of time series
def first_example():
    """Worked example: eight daily values, first and seasonal (lag 4) differences, lag-1 autocorrelation."""
    y = np.array([10.0, 12, 14, 11, 12, 14, 16, 13])
    return {"diff1": np.diff(y).tolist(), "diff4": (y[4:] - y[:4]).tolist(), "acf1": acf(y, 1), "mean": float(y.mean())}


def random_walk_variance(n_walks: int = 4000, length: int = 100, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n_walks, length)).cumsum(axis=1)
    return {"var10": float(w[:, 9].var()), "var100": float(w[:, 99].var())}


def spurious_regression(pairs: int = 2000, length: int = 100, seed: int = 0) -> dict:
    """Regress one random walk on another, independent one: share of |t| > 1.96 and mean R^2, in levels and in first
    differences. The true coefficient is 0, so a valid test rejects 5% of the time."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("levels", "differences"):
        rej, r2s = 0, []
        for _ in range(pairs):
            x = rng.standard_normal(length).cumsum()
            y = rng.standard_normal(length).cumsum()
            if name == "differences":
                x, y = np.diff(x), np.diff(y)
            X = np.column_stack([np.ones(len(x)), x])
            coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ coef
            s2 = resid @ resid / (len(y) - 2)
            se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            rej += abs(coef[1] / se) > 1.96
            r2s.append(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())))
        out[name] = {"reject": rej / pairs, "r2": float(np.mean(r2s))}
    return out


# ---------------------------------------------- 2. exponential smoothing and ARIMA
def ses_example():
    """Worked example: simple exponential smoothing with alpha = 0.5 on five values."""
    y = np.array([20.0, 24, 22, 30, 26])
    yhat, nxt = ses(y, 0.5)
    return yhat.tolist(), float(nxt)


def ar1_experiment(phi: float = 0.7, sigma: float = 1.0, n: int = 500, sims: int = 2000, horizons=(1, 5, 20),
                   seed: int = 0) -> dict:
    """Fit AR(1) to one simulated series; then, over many simulated futures, compare the empirical forecast-error
    variance with sigma^2 (1 - phi^(2h)) / (1 - phi^2) and the coverage of the 95% interval built from it."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + sigma * rng.standard_normal()
    c, ph, s = ar_fit(y, 1)
    out = {"c": float(c), "phi": float(ph[0]), "sigma": float(s), "rows": []}
    H = max(horizons)
    paths = np.zeros((sims, H))
    last = y[-1]
    prev = np.full(sims, last)
    for h in range(H):
        prev = phi * prev + sigma * rng.standard_normal(sims)
        paths[:, h] = prev
    for h in horizons:
        point = phi ** h * last
        var = sigma ** 2 * (1 - phi ** (2 * h)) / (1 - phi ** 2)
        err = paths[:, h - 1] - point
        out["rows"].append((h, float(var), float(err.var()), float((np.abs(err) <= 1.96 * np.sqrt(var)).mean())))
    out["limit_var"] = sigma ** 2 / (1 - phi ** 2)
    return out


def dickey_fuller(sims: int = 20000, n: int = 100, seed: int = 0) -> dict:
    """Distribution of the t statistic of gamma in  dy[t] = a + gamma y[t-1] + e[t]  when y is a random walk
    (gamma = 0): its 5% quantile, against the 5% quantile -1.645 of the normal distribution."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((sims, n)).cumsum(axis=1)
    dy, lag = np.diff(y, axis=1), y[:, :-1]
    lc = lag - lag.mean(1, keepdims=True)
    dc = dy - dy.mean(1, keepdims=True)
    g = (lc * dc).sum(1) / (lc * lc).sum(1)
    resid = dc - g[:, None] * lc
    se = np.sqrt((resid ** 2).sum(1) / (n - 1 - 2) / (lc * lc).sum(1))
    t = g / se
    return {"q05": float(np.quantile(t, 0.05)), "q01": float(np.quantile(t, 0.01)),
            "reject_normal": float((t < -1.645).mean())}


# ---------------------------------------------- 3--4. P02 backtest: benchmarks, ETS, a global model
HORIZON, FOLDS = 28, 4


def _features(d, gap: int = HORIZON, leak: bool = False):
    """Design matrix for every (series, day): lags and rolling means known `gap` days ahead, calendar, promotion,
    holiday, series identifiers. With leak=True a 7-day rolling mean that INCLUDES the target day is added."""
    S, T = d["sales"].shape
    rows = []
    t = np.arange(T)
    for s in range(S):
        y = d["sales"][s].astype(float)
        f = lag_features(y, gap)
        cols = [f[k] for k in sorted(f)]
        cols += [d["dow"], np.sin(2 * np.pi * t / 365.25), np.cos(2 * np.pi * t / 365.25), t / 365,
                 d["promo"][s].astype(float), d["holiday"].astype(float), np.full(T, s), np.full(T, d["item"][s]),
                 np.full(T, d["store"][s])]
        if leak:
            cols.append(np.convolve(y, np.ones(7), "full")[:T] / 7)
        rows.append(np.column_stack(cols))
    return np.stack(rows)                                   # (S, T, features)


def _gbm(X, y, loss="poisson", quantile=None, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    kw = {"quantile": quantile} if loss == "quantile" else {}
    return HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=seed, **kw).fit(X, y)


def backtest(seed: int = 0, leak: bool = False) -> dict:
    """Rolling-origin evaluation on P02: 4 origins, 28-day horizon each, all 32 series. Methods: naive (last value),
    seasonal naive (same weekday last week), additive Holt-Winters per series (m = 7, fitted on the last 365 days), a
    global gradient-boosting model with Poisson loss on lag features, and the oracle (the true expected demand).
    Returns WAPE and mean MASE (seasonal naive scaling, m = 7) per method, averaged over origins."""
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y, S, T = d["sales"].astype(float), *d["sales"].shape
    F = _features(d, leak=leak)
    res = {k: {"wape": [], "mase": []} for k in ("naive", "seasonal_naive", "holt_winters", "global_gbm", "oracle")}
    start = 120
    for f in range(FOLDS):
        o = T - HORIZON * (FOLDS - f)
        test = slice(o, o + HORIZON)
        Xtr = F[:, start:o].reshape(-1, F.shape[2])
        ytr = y[:, start:o].reshape(-1)
        model = _gbm(Xtr, ytr, seed=seed)
        preds = {"naive": np.repeat(y[:, o - 1:o], HORIZON, axis=1),
                 "seasonal_naive": np.stack([np.resize(y[s, o - 7:o], HORIZON) for s in range(S)]),
                 "global_gbm": model.predict(F[:, test].reshape(-1, F.shape[2])).reshape(S, HORIZON),
                 "oracle": d["mean"][:, test]}
        hw = np.empty((S, HORIZON))
        for s in range(S):
            hist = y[s, o - 365:o]
            a, b, g = fit_holt_winters(hist)
            _, fc = holt_winters(hist, a, b, g, 7)
            hw[s] = [max(fc(h), 0.0) for h in range(1, HORIZON + 1)]
        preds["holt_winters"] = hw
        for k, p in preds.items():
            res[k]["wape"].append(wape(y[:, test], p))
            res[k]["mase"].append(float(np.mean([mase(y[s, test], p[s], y[s, :o], 7) for s in range(S)])))
    return {k: {m: float(np.mean(v)) for m, v in r.items()} for k, r in res.items()}


def mape_failure() -> dict:
    """MAPE, WAPE and MASE of the seasonal naive forecast on the last 28 days, for a fast-moving and a slow-moving
    item of store 0 (the slow item has zero-sales days, where the percentage error is undefined)."""
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y = d["sales"].astype(float)
    T = y.shape[1]
    out = {}
    for name, s in (("fast", 0), ("slow", int(np.flatnonzero(d["item"] == d["item"].max())[0]))):
        a, p = y[s, T - HORIZON:], np.resize(y[s, T - HORIZON - 7:T - HORIZON], HORIZON)
        pos = a > 0
        out[name] = {"zeros": int((~pos).sum()), "mape_positive": float(np.mean(np.abs(a[pos] - p[pos]) / a[pos])),
                     "wape": wape(a, p), "mase": float(mase(a, p, y[s, :T - HORIZON], 7)), "mean": float(a.mean())}
    return out


# ---------------------------------------------- 5. probabilistic forecasts
def interval_experiment(seed: int = 0) -> dict:
    """80% intervals on the last 28 days of P02 from three methods: the Poisson global model's point forecast plus or
    minus 1.2816 times the standard deviation of its residuals on the previous 28 days (Gaussian); two quantile
    gradient-boosting models (q = 0.1 and 0.9); and the oracle negative binomial quantiles. Coverage overall and on
    the slow-moving items, mean width, and mean pinball loss of the two bounds."""
    from scipy.stats import nbinom
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y, (S, T) = d["sales"].astype(float), d["sales"].shape
    F = _features(d)
    o, start = T - HORIZON, 120
    val = slice(o - HORIZON, o)
    Xtr, ytr = F[:, start:o].reshape(-1, F.shape[2]), y[:, start:o].reshape(-1)
    Xte = F[:, o:].reshape(-1, F.shape[2])
    yte = y[:, o:]
    point = _gbm(Xtr, ytr, seed=seed)
    # residual scale from a model fitted before the validation window
    early = _gbm(F[:, start:o - HORIZON].reshape(-1, F.shape[2]), y[:, start:o - HORIZON].reshape(-1), seed=seed)
    sd = np.std(y[:, val] - early.predict(F[:, val].reshape(-1, F.shape[2])).reshape(S, HORIZON))
    p = point.predict(Xte).reshape(S, HORIZON)
    bounds = {"gaussian": (p - 1.2816 * sd, p + 1.2816 * sd)}
    lo = _gbm(Xtr, ytr, loss="quantile", quantile=0.1, seed=seed).predict(Xte).reshape(S, HORIZON)
    hi = _gbm(Xtr, ytr, loss="quantile", quantile=0.9, seed=seed).predict(Xte).reshape(S, HORIZON)
    bounds["quantile_gbm"] = (lo, hi)
    k, mu = d["dispersion"], d["mean"][:, o:]
    bounds["oracle"] = (nbinom.ppf(0.1, k, k / (k + mu)), nbinom.ppf(0.9, k, k / (k + mu)))
    slow = d["item"] == d["item"].max()
    out = {"sd": float(sd)}
    for name, (lo_, hi_) in bounds.items():
        inside = (yte >= lo_) & (yte <= hi_)
        out[name] = {"coverage": float(inside.mean()), "coverage_slow": float(inside[slow].mean()),
                     "width": float((hi_ - lo_).mean()), "negative_lower": float((lo_ < 0).mean()),
                     "pinball": float((pinball(yte, lo_, 0.1) + pinball(yte, hi_, 0.9)) / 2)}
    return out


# ---------------------------------------------- 6. anomaly detection
def anomaly_experiment(seed: int = 0) -> dict:
    """Plant 8 spikes (sales tripled) and a 7-day stock-out (zero sales) in the last year of series 0 of P02, then
    detect them with: a global z-score on the raw sales (|z| > 3); a robust z-score of the residual against the median
    of the same weekday over the previous 4 weeks (|z| > 3.5, scale 1.4826 MAD); a probabilistic rule (negative
    binomial tail probability below 0.001 around the same baseline, dispersion estimated from the history); and the
    same rule plus runs of zero-sales days whose joint probability is below 0.001.
    Precision and recall over the 15 planted days."""
    from scipy.stats import nbinom
    from aiguide.datasets import p02_demand
    d = p02_demand()
    rng = np.random.default_rng(seed)
    y = d["sales"][0].astype(float).copy()
    T = len(y)
    days = np.arange(T - 365, T)
    spikes = np.sort(rng.choice(days[28:-20], 8, replace=False))
    stock = np.arange(T - 120, T - 113)
    y[spikes] = np.round(3 * y[spikes] + 10)
    y[stock] = 0
    truth = np.zeros(T, bool)
    truth[spikes] = truth[stock] = True
    base = np.full(T, np.nan)
    for t in days:
        base[t] = np.median(y[[t - 7, t - 14, t - 21, t - 28]])
    resid = y - base
    r = resid[days]
    mad = np.median(np.abs(r - np.median(r)))
    flags = {"global_z": np.abs(y - y[days].mean()) / y[days].std() > 3,
             "robust_residual": np.abs(resid - np.median(r)) / (1.4826 * mad) > 3.5}
    hist = y[: T - 365]
    m, v = hist.mean(), hist.var()
    k = m * m / max(v - m, 1e-9)                             # method-of-moments dispersion
    mu = np.maximum(base, 0.5)
    lo_tail = nbinom.cdf(y, k, k / (k + mu))
    hi_tail = nbinom.sf(y - 1, k, k / (k + mu))
    flags["probabilistic"] = np.minimum(lo_tail, hi_tail) < 1e-3
    # a run of zero-sales days is judged as a whole: probability that every day of the run is zero
    p0 = nbinom.pmf(0, k, k / (k + mu))
    run = np.zeros(T, bool)
    t = T - 365
    while t < T:
        if y[t] == 0:
            e = t
            while e < T and y[e] == 0:
                e += 1
            if np.prod(p0[t:e]) < 1e-3:
                run[t:e] = True
            t = e
        else:
            t += 1
    flags["probabilistic_runs"] = flags["probabilistic"] | run
    out = {"k_hat": float(k)}
    for name, f in flags.items():
        f = f.copy()
        f[: T - 365] = False
        tp = int((f & truth).sum())
        out[name] = {"flagged": int(f.sum()), "tp": tp, "precision": tp / max(int(f.sum()), 1),
                     "recall": tp / int(truth.sum()), "stockout_found": int((f & truth)[stock].sum())}
    return out


# ---------------------------------------------- figure coordinates
def ar1_variance_curve(horizons=(1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)) -> dict:
    """Figure: forecast-error variance of AR(1) (phi 0.7, sigma 1) by horizon, formula and simulation (3 decimals)."""
    r = ar1_experiment(horizons=horizons)
    return {"formula": [(h, round(v, 3)) for h, v, _, _ in r["rows"]],
            "simulated": [(h, round(e, 3)) for h, _, e, _ in r["rows"]]}


def weekly_totals() -> list:
    """Figure: total P02 sales of all series per week (156 full weeks), in thousands of units, 2 decimals."""
    from aiguide.datasets import p02_demand
    y = p02_demand()["sales"].sum(axis=0)
    w = y[: 7 * (len(y) // 7)].reshape(-1, 7).sum(axis=1)
    return [(i + 1, round(float(v) / 1000, 2)) for i, v in enumerate(w)]
