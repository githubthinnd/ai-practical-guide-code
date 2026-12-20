"""Reference solution of project P02, milestone 0 (Appendix F): demand forecasting by store and product.

Reuses the chapter "Time Series Forecasting" (aiguide.timeseries): its rolling-origin backtest gives the point
forecasts; this module adds the leakage check, the share of the WAPE gap closed, and negative binomial prediction
intervals around the global model's Poisson forecast, with the dispersion estimated on a validation window before each
origin. Counts are discrete, so interval coverage is also measured with the randomized PIT. Requires numpy, scipy and
scikit-learn.
"""
import numpy as np


# ---------------------------------------------- listings
def gap_closed(wape_model, wape_naive, wape_oracle):
    """Share of the WAPE gap from seasonal naive to oracle
    that a model closes."""
    return (wape_naive - wape_model) / (wape_naive - wape_oracle)


def leak_check(results, oracle="oracle"):
    """Methods whose backtest WAPE beats the oracle: a leak for models
    that estimate the expected demand and cannot beat it without one."""
    best = results[oracle]["wape"]
    return sorted(k for k, r in results.items()
                  if k != oracle and r["wape"] < best)


def nb_dispersion(y, mu):
    """Method-of-moments k of a negative binomial (variance
    mu + mu^2 / k) from validation actuals y and forecasts mu."""
    inv_k = ((y - mu) ** 2 - mu).sum() / (mu ** 2).sum()
    return 1.0 / max(float(inv_k), 1e-6)


def nb_interval(mu, k, level):
    """Central interval of a negative binomial with mean mu."""
    from scipy.stats import nbinom
    a = (1 - level) / 2
    p = k / (k + mu)
    return nbinom.ppf(a, k, p), nbinom.ppf(1 - a, k, p)


def randomized_pit(y, mu, k, rng):
    """PIT of a count: uniform on [F(y-1), F(y)]; exactly uniform on
    (0, 1) when the forecast distribution is right."""
    from scipy.stats import nbinom
    p = k / (k + mu)
    lo, hi = nbinom.cdf(y - 1, k, p), nbinom.cdf(y, k, p)
    return lo + rng.random(np.shape(y)) * (hi - lo)


# ---------------------------------------------- experiments
QUANTILES = (0.025, 0.1, 0.9, 0.975)
LEVELS = (0.8, 0.95)


def interval_backtest(seed: int = 0) -> dict:
    """80% and 95% negative binomial intervals on the same 4 rolling origins (28-day horizon) as the chapter's backtest.
    At each origin o: a Poisson gradient-boosting model fitted on days [120, o - 28) forecasts the validation window
    [o - 28, o), whose residuals give the dispersion k; the model refitted on [120, o) gives the test means. Reports, for
    the model and for the oracle (true mean, k = 5): nominal coverage overall, on the 28 fast-moving and the 4 slow-moving
    series; randomized-PIT coverage on the same groups; mean width; mean pinball loss over the quantiles 0.025, 0.1,
    0.9, 0.975; and the dispersion estimated at each origin."""
    from scipy.stats import nbinom
    from aiguide import timeseries as ts
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y, (S, T) = d["sales"].astype(float), d["sales"].shape
    F = ts._features(d)
    H, start = ts.HORIZON, 120
    slow = d["item"] == d["item"].max()
    rng = np.random.default_rng(seed)
    flat = lambda a, b: F[:, a:b].reshape(-1, F.shape[2])
    acc = {m: {"y": [], "mu": [], "k": []} for m in ("model", "oracle")}
    for f in range(ts.FOLDS):
        o = T - H * (ts.FOLDS - f)
        early = ts._gbm(flat(start, o - H), y[:, start:o - H].reshape(-1), seed=seed)
        mu_val = np.maximum(early.predict(flat(o - H, o)).reshape(S, H), 1e-3)
        k = nb_dispersion(y[:, o - H:o], mu_val)
        model = ts._gbm(flat(start, o), y[:, start:o].reshape(-1), seed=seed)
        mu = np.maximum(model.predict(flat(o, o + H)).reshape(S, H), 1e-3)
        for m, (mm, kk) in (("model", (mu, k)), ("oracle", (d["mean"][:, o:o + H], d["dispersion"]))):
            acc[m]["y"].append(y[:, o:o + H])
            acc[m]["mu"].append(mm)
            acc[m]["k"].append(np.full((S, H), kk))
    out = {"k_by_origin": [float(a[0, 0]) for a in acc["model"]["k"]]}
    for m, a in acc.items():
        Y, MU, K = (np.concatenate(a[x], axis=1) for x in ("y", "mu", "k"))
        pit = randomized_pit(Y, MU, K, rng)
        r = {}
        for level in LEVELS:
            lo, hi = nb_interval(MU, K, level)
            inside = (Y >= lo) & (Y <= hi)
            a_ = (1 - level) / 2
            pin = (pit >= a_) & (pit <= 1 - a_)
            r[level] = {"coverage": float(inside.mean()), "coverage_fast": float(inside[~slow].mean()),
                        "coverage_slow": float(inside[slow].mean()), "pit": float(pin.mean()),
                        "pit_fast": float(pin[~slow].mean()), "pit_slow": float(pin[slow].mean()),
                        "width": float((hi - lo).mean())}
        qs = [nbinom.ppf(q, K, K / (K + MU)) for q in QUANTILES]
        r["pinball"] = float(np.mean([ts.pinball(Y, qp, q) for qp, q in zip(qs, QUANTILES)]))
        out[m] = r
    return out
