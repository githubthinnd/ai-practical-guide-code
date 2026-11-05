"""Fairness metrics, bias mitigation and the experiments of the chapter "Fairness and AI Ethics".

The data come from a credit generator whose truth is known: repayment depends only on three financial features, with
no direct effect of the group. Group B has lower feature means (a trace of history), lives mostly in two districts
(a proxy), and some of its repaid loans are recorded as defaults (measurement bias). Every method can therefore be
judged against the true labels and the true repayment probability, not only against the recorded labels.
"""
import math

import numpy as np


def group_rates(y, approve, g):
    """Selection rate, TPR, FPR and PPV per group (y=1: repaid)."""
    out = {}
    for k in np.unique(g):
        yk, ak = y[g == k], approve[g == k]
        out[int(k)] = {
            "selection": ak.mean(),
            "tpr": ak[yk == 1].mean(),
            "fpr": ak[yk == 0].mean(),
            "ppv": yk[ak == 1].mean(),
        }
    return out


def fpr_from(prevalence, ppv, tpr):
    """FPR implied by prevalence, PPV and TPR."""
    odds = prevalence / (1 - prevalence)
    return odds * (1 - ppv) / ppv * tpr


def reweigh(y, g):
    """Kamiran--Calders weights P(g)P(y)/P(g,y)."""
    w = np.empty(len(y))
    for k in np.unique(g):
        for c in (0, 1):
            cell = (g == k) & (y == c)
            expected = (g == k).mean() * (y == c).mean()
            w[cell] = expected / cell.mean()
    return w


def threshold_for(score, rate, among=None):
    """Threshold approving a share rate of score (of score[among])."""
    s = score if among is None else score[among]
    s = np.sort(s)[::-1]
    k = max(1, int(round(rate * len(s))))
    return s[k - 1]


# ---------------------------------------------------------------------------------------------------------------
# Data generator and experiments (not printed in the book).

DISTRICTS_A = (0.25, 0.25, 0.20, 0.20, 0.05, 0.05)
DISTRICTS_B = (0.05, 0.05, 0.025, 0.025, 0.425, 0.425)
COEF = (1.0, 1.2, 0.8, -1.0)          # intercept, income, credit history, debt ratio (log-odds of repayment)
GAIN, LOSS = 1.0, 4.0                 # profit of a repaid loan and loss of a default, in units of the interest
BAYES_THRESHOLD = LOSS / (GAIN + LOSS)


def credit_data(n, seed, share_b=0.25, flip=0.15):
    """Applicants with known repayment probability. flip: share of group B's repaid loans recorded as defaults."""
    rng = np.random.default_rng(seed)
    g = (rng.random(n) < share_b).astype(int)
    z = np.c_[rng.normal(-0.6 * g, 1.0), rng.normal(-0.4 * g, 1.0), rng.normal(0.0, 1.0, n)]
    d = np.where(g == 1, rng.choice(6, n, p=DISTRICTS_B), rng.choice(6, n, p=DISTRICTS_A))
    p = 1 / (1 + np.exp(-(COEF[0] + z @ np.array(COEF[1:]))))
    y = (rng.random(n) < p).astype(int)
    recorded = y.copy()
    recorded[(g == 1) & (y == 1) & (rng.random(n) < flip)] = 0
    return {"g": g, "z": z, "d": d, "p": p, "y": y, "recorded": recorded}


def features(data, district=True, group=False):
    cols = [data["z"]]
    if district:
        cols.append(np.eye(6)[data["d"]][:, 1:])
    if group:
        cols.append(data["g"][:, None])
    return np.hstack(cols)


def fit(data, label, district=True, group=False, weights=None):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=2000)
    model.fit(features(data, district, group), data[label], sample_weight=weights)
    return lambda d: model.predict_proba(features(d, district, group))[:, 1]


def expected_profit(p, approve):
    """Expected profit per applicant computed with the true repayment probability (noise-free)."""
    return float(np.mean(approve * (GAIN * p - LOSS * (1 - p))))


SPLITS = {"train": (20000, 11), "valid": (10000, 12), "test": (40000, 13)}


def splits(flip=0.15):
    return {k: credit_data(n, seed, flip=flip) for k, (n, seed) in SPLITS.items()}


def summarize(data, approve, score=None):
    """Per-group rates against the true and the recorded labels, plus expected profit."""
    true = group_rates(data["y"], approve, data["g"])
    rec = group_rates(data["recorded"], approve, data["g"])
    out = {"true": true, "recorded": rec, "profit": expected_profit(data["p"], approve)}
    if score is not None:
        out["mean_score"] = {k: float(score[data["g"] == k].mean()) for k in (0, 1)}
    return out


def bias_sources_experiment():
    """Section 1: base rates, proxy strength, effect of measurement bias and of removing the group or the proxy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    s = splits()
    tr, te = s["train"], s["test"]
    out = {"share_b": float(te["g"].mean())}
    for k in (0, 1):
        m = te["g"] == k
        out[f"base_true_{k}"] = float(te["y"][m].mean())
        out[f"base_recorded_{k}"] = float(te["recorded"][m].mean())
        out[f"mean_p_{k}"] = float(te["p"][m].mean())
    proxy = LogisticRegression(max_iter=2000).fit(np.eye(6)[tr["d"]][:, 1:], tr["g"])
    out["proxy_auc"] = float(roc_auc_score(te["g"], proxy.predict_proba(np.eye(6)[te["d"]][:, 1:])[:, 1]))
    models = {
        "true_label": fit(tr, "y"),
        "with_group": fit(tr, "recorded", group=True),
        "unaware": fit(tr, "recorded"),
        "no_proxy": fit(tr, "recorded", district=False),
    }
    out["bayes"] = summarize(te, te["p"] >= BAYES_THRESHOLD, te["p"])
    for name, f in models.items():
        score = f(te)
        out[name] = summarize(te, score >= BAYES_THRESHOLD, score)
    return out


def definitions_experiment():
    """Section 2: the true probability is calibrated in each group, yet one threshold breaks parity and odds."""
    te = splits()["test"]
    approve = te["p"] >= BAYES_THRESHOLD
    out = summarize(te, approve)
    bins = np.linspace(0, 1, 11)
    calib = {}
    for k in (0, 1):
        m = te["g"] == k
        idx = np.clip(np.digitize(te["p"][m], bins) - 1, 0, 9)
        calib[k] = [(float(te["p"][m][idx == b].mean()), float(te["y"][m][idx == b].mean()), int((idx == b).sum()))
                    for b in range(10) if (idx == b).sum() >= 200]
    out["calibration"] = calib
    for k in (0, 1):
        r = out["true"][k]
        prev = float(te["y"][te["g"] == k].mean())
        out[f"identity_{k}"] = (prev, r["fpr"], fpr_from(prev, r["ppv"], r["tpr"]))
    return out


def _search(score, data, labels, rule, grid):
    """Pick the common target (selection rate or TPR) that maximises validation profit computed with labels."""
    best = None
    for target in grid:
        thr = {}
        for k in (0, 1):
            m = data["g"] == k
            among = None if rule == "parity" else (labels[m] == 1)
            thr[k] = threshold_for(score[m], target, among)
        approve = score >= np.where(data["g"] == 1, thr[1], thr[0])
        profit = np.mean(approve * np.where(labels == 1, GAIN, -LOSS))
        if best is None or profit > best[0]:
            best = (profit, target, thr)
    return best[1], best[2]


def apply_thresholds(score, g, thr):
    return score >= np.where(g == 1, thr[1], thr[0])


def mitigation_experiment():
    """Section 3: mitigation methods trained and tuned on recorded labels, judged against the truth."""
    s = splits()
    tr, va, te = s["train"], s["valid"], s["test"]
    unaware = fit(tr, "recorded")
    w = reweigh(tr["recorded"], tr["g"])
    reweighed = fit(tr, "recorded", weights=w)
    repaired = fit(tr, "y")
    out = {"weights": {(k, c): float(w[(tr["g"] == k) & (tr["recorded"] == c)][0]) for k in (0, 1) for c in (0, 1)}}
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    rows = {}
    rows["bayes"] = summarize(te, te["p"] >= BAYES_THRESHOLD)
    for name, f in (("unaware", unaware), ("reweighed", reweighed), ("repaired", repaired)):
        rows[name] = summarize(te, f(te) >= BAYES_THRESHOLD, f(te))
    sv, st = unaware(va), unaware(te)
    for rule in ("parity", "opportunity"):
        target, thr = _search(sv, va, va["recorded"], rule, grid)
        rows[f"post_{rule}"] = summarize(te, apply_thresholds(st, te["g"], thr))
        rows[f"post_{rule}"]["target"] = float(target)
        rows[f"post_{rule}"]["thresholds"] = {k: float(v) for k, v in thr.items()}
    # Constrained optimum with the truth: thresholds on the true probability, equal true TPR, best expected profit.
    target, thr = _search(va["p"], va, va["y"], "opportunity", grid)
    rows["oracle_opportunity"] = summarize(te, apply_thresholds(te["p"], te["g"], thr))
    rows["oracle_opportunity"]["thresholds"] = {k: float(v) for k, v in thr.items()}
    out["rows"] = rows
    return out


def calibration_by_group(bins=10, min_count=150):
    """Section 1 figure: the model trained on recorded labels, binned by score, against recorded and true rates."""
    s = splits()
    score = fit(s["train"], "recorded")(s["test"])
    te = s["test"]
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(score, edges) - 1, 0, bins - 1)
    out = {}
    for k in (0, 1):
        pts = []
        for b in range(bins):
            m = (te["g"] == k) & (idx == b)
            if m.sum() >= min_count:
                pts.append((round(float(score[m].mean()), 3), round(float(te["recorded"][m].mean()), 3),
                            round(float(te["y"][m].mean()), 3), int(m.sum())))
        out[k] = pts
    return out


def audit_experiment(n=2000, seed=21):
    """Section 5: per-group rates with Wilson intervals on an audit sample of n applicants with true outcomes."""
    from aiguide.statistics import wilson_ci

    s = splits()
    va, te = s["valid"], s["test"]
    f = fit(s["train"], "recorded")
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    _, thr = _search(f(va), va, va["recorded"], "opportunity", grid)
    idx = np.random.default_rng(seed).choice(len(te["y"]), n, replace=False)
    g, y = te["g"][idx], te["y"][idx]
    approve = apply_thresholds(f(te)[idx], g, thr)
    out = {}
    for k in (0, 1):
        m = g == k
        cells = {"selection": (approve[m].sum(), m.sum()),
                 "tpr": (approve[m & (y == 1)].sum(), (m & (y == 1)).sum()),
                 "fpr": (approve[m & (y == 0)].sum(), (m & (y == 0)).sum()),
                 "ppv": (y[m & approve].sum(), (m & approve).sum())}
        out[k] = {name: (int(a), int(b), a / b, wilson_ci(int(a), int(b))) for name, (a, b) in cells.items()}
    return out


def training_emissions(gpus, kw_per_gpu, hours, pue, kg_per_kwh):
    """Energy (kWh) and emissions (kg CO2e) of a training run."""
    it_energy = gpus * kw_per_gpu * hours
    energy = it_energy * pue
    return it_energy, energy, energy * kg_per_kwh
