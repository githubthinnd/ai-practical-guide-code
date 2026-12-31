"""MLOps: automating the model life cycle (chapter: MLOps: Automating the Model Life Cycle).

Every experiment has a known answer. The P01 customers carry the generator's true churn probabilities (see
aiguide.framing), so the true quality of any model (its AUC against the true probabilities, the expected profit of the
campaign it drives) is known exactly, without sampling noise. Planted bugs, a drift of known speed, a label-pipeline
fault in a known month and pipeline steps of known duration and failure rate give the other answers. Durations, sizes
and rates are illustrative assumptions stated in the chapter. Requires numpy; the P01 experiments need scikit-learn.
"""
import hashlib
import json

import numpy as np


# ---------------------------------------------- listings
def run_id(record):
    """Content address of a training run: the same data,
    code, parameters, seed and environment give the same
    id; any change gives a new one."""
    blob = json.dumps(record, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def promote(cand, champ, gates):
    """Registry gate: promote `cand` over `champ` only if
    every gate passes. A gate maps (cand, champ) to
    (passed, message); the failures are kept for the log."""
    failed = [msg for gate in gates
              for ok, msg in [gate(cand, champ)] if not ok]
    return not failed, failed


def directional(predict, X, col, delta, share=0.99):
    """Directional expectation test: raising feature `col`
    by `delta` must raise the score for at least `share`
    of the rows."""
    X2 = X.copy()
    X2[:, col] += delta
    return float(np.mean(predict(X2) > predict(X))) >= share


def plan_run(steps, deps, changed):
    """Steps to rerun when the steps in `changed` changed: a
    step reruns if it changed or any upstream step reruns.
    `steps` must be in topological order."""
    rerun = set()
    for s in steps:
        if s in changed or any(d in rerun for d in deps[s]):
            rerun.add(s)
    return [s for s in steps if s in rerun]


def critical_path(steps, deps, time):
    """Wall-clock time with unlimited parallel workers: the
    longest chain of dependent steps."""
    finish = {}
    for s in steps:
        start = max((finish[d] for d in deps[s]), default=0)
        finish[s] = start + time[s]
    return max(finish.values())


def expected_time(times, q, retry_step=True):
    """Expected run time of steps run in sequence, each failing
    at its end with probability q: retry the failed step
    only, or restart the whole pipeline."""
    if retry_step:
        return sum(t / (1 - q) for t in times)
    reach = np.cumprod([1.0] + [1 - q] * (len(times) - 1))
    return float(np.dot(times, reach)) / (1 - q) ** len(times)


# ---------------------------------------------- helpers
def true_auc(score, p):
    """AUC of `score` against the true churn probabilities: the
    expected share of (churner, non-churner) pairs ordered
    correctly, each pair weighted by p_i (1 - p_j), ties
    counted half. No labels, so no sampling noise."""
    score, p = np.asarray(score, float), np.asarray(p, float)
    uniq, inv = np.unique(score, return_inverse=True)
    neg = 1 - p
    g_neg = np.bincount(inv, weights=neg, minlength=len(uniq))
    below = np.concatenate([[0.0], np.cumsum(g_neg)[:-1]])
    num = np.sum(p * (below[inv] + 0.5 * (g_neg[inv] - neg)))
    den = p.sum() * neg.sum() - np.sum(p * neg)
    return float(num / den)


def _p01():
    from aiguide import framing as F
    return F, *F.p01_arrays()


def _lr(C=1.0, weight=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight=weight))


# ---------------------------------------------- 2. tracking and registry: the winner's curse
def candidate_configs(k: int = 50, seed: int = 0) -> list:
    """`k` random configurations of a logistic model: a random subset of at least two of the six P01 features and a
    regularization strength C drawn log-uniformly in [1e-3, 1e2]."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        cols = sorted(rng.choice(6, size=rng.integers(2, 7), replace=False).tolist())
        out.append({"cols": cols, "C": float(10 ** rng.uniform(-3, 2))})
    return out


def selection_experiment(ks=(1, 2, 5, 10, 20, 50), trials: int = 400, train: int = 1500, val: int = 500,
                         test: int = 1500, seed: int = 0) -> dict:
    """Pick the best of k candidates by AUC on a validation sample, as a tuning loop does. The candidates are trained
    once on `train` customers. Each trial shuffles the candidates (the k compared are the first k), draws a validation
    sample and a test sample from the remaining customers, and draws their labels afresh from the true probabilities.
    Reports, for each k, the mean validation AUC of the winner, its true AUC (against the true probabilities of all 5000
    customers), its AUC on the untouched test sample, and the true AUC of the truly best of the k candidates."""
    from sklearn.metrics import roc_auc_score
    F, X, y, p = _p01()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, pool = idx[:train], idx[train:]
    configs = candidate_configs(max(ks), seed)
    scores, true = [], []
    for c in configs:
        m = _lr(c["C"]).fit(X[tr][:, c["cols"]], y[tr])
        s = m.predict_proba(X[:, c["cols"]])[:, 1]
        scores.append(s)
        true.append(true_auc(s, p))
    true = np.array(true)
    rows = {k: {"val": [], "true": [], "test": [], "best_true": []} for k in ks}
    for _ in range(trials):
        order = rng.permutation(len(configs))
        sample = rng.permutation(pool)
        v, t = sample[:val], sample[val:val + test]
        yv, yt = rng.random(val) < p[v], rng.random(test) < p[t]
        val_auc = np.array([roc_auc_score(yv, scores[i][v]) for i in order])
        for k in ks:
            w = order[int(np.argmax(val_auc[:k]))]
            rows[k]["val"].append(val_auc[:k].max())
            rows[k]["true"].append(true[w])
            rows[k]["test"].append(roc_auc_score(yt, scores[w][t]))
            rows[k]["best_true"].append(true[order[:k]].max())
    out = {"ceiling": true_auc(p, p), "true_range": (float(true.min()), float(true.max())),
           "true_sd": float(true.std())}
    for k in ks:
        out[k] = {key: float(np.mean(v)) for key, v in rows[k].items()}
    return out


# ---------------------------------------------- 3. testing ML systems: planted bugs against tests
TOL_CALIB, TOL_AUC, SLICE_SE = 0.02, 0.01, 3.0


def _serving(X, missing, bug):
    """The serving path's feature code. Columns: log spend, tenure, calls, days since login (missing filled with 30 as in
    training), plan, highlands. `bug` plants one serving-side defect."""
    X = X.copy()
    if bug == "swap":                       # tenure and calls passed in the wrong order
        X[:, [1, 2]] = X[:, [2, 1]]
    elif bug == "fill":                     # missing login filled with 0 instead of 30
        X[missing, 3] = 0
    return X


def bug_experiment(seed: int = 0) -> dict:
    """A reference logistic model (all six features) and five defective versions, each with one planted bug:
    `calib` trains with balanced class weights (probabilities inflated); `clip` caps support calls at 1 in the feature
    code used for both training and serving; `region` drops the highlands feature; `swap` and `fill` are serving-only
    bugs in the feature code (see `_serving`). Five tests are run on each version: an offline AUC gate against the
    reference, a calibration gate, a slice calibration gate (highlands customers and customers with missing login; the gap may not exceed `SLICE_SE`
    standard errors of the slice's observed churn rate), a
    directional test (two more support calls must raise the score), and a training/serving consistency test (serving
    and offline predictions on the same customers agree). Also the true AUC and expected profit (true probabilities)
    of what serving actually does."""
    from sklearn.metrics import roc_auc_score
    from aiguide.datasets import p01_churn
    F, X, y, p = _p01()
    missing = np.array([r["days_since_login"] is None for r in p01_churn()])
    tr, te = F.split(len(y), seed)
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    all_cols = [0, 1, 2, 3, 4, 5]

    def build(name):
        cols, weight, clip = all_cols, None, False
        if name == "calib":
            weight = "balanced"
        elif name == "clip":
            clip = True
        elif name == "region":
            cols = [0, 1, 2, 3, 4]

        def feat(A):
            A = A.copy()
            if clip:
                A[:, 2] = np.minimum(A[:, 2], 1)
            return A[:, cols]
        model = _lr(weight=weight).fit(feat(X[tr]), y[tr])
        offline = lambda A: model.predict_proba(feat(A))[:, 1]
        bug = name if name in ("swap", "fill") else None
        serve = lambda A, miss: model.predict_proba(feat(_serving(A, miss, bug)))[:, 1]
        return offline, serve

    ref_off, _ = build("ref")
    ref_auc = roc_auc_score(y[te], ref_off(X[te]))
    slices = {"highlands": X[te][:, 5] == 1, "missing_login": missing[te]}
    out = {"break_even": be, "slices": {k: int(v.sum()) for k, v in slices.items()}}
    for name in ("ref", "calib", "clip", "region", "swap", "fill"):
        offline, serve = build(name)
        q = offline(X[te])
        s = serve(X[te], missing[te])
        auc = roc_auc_score(y[te], q)
        gaps = {k: abs(float(q[m].mean() - y[te][m].mean())) for k, m in slices.items()}
        tol = {k: SLICE_SE * float(np.sqrt(y[te][m].mean() * (1 - y[te][m].mean()) / m.sum())) for k, m in slices.items()}
        tests = {"auc": bool(auc >= ref_auc - TOL_AUC),
                 "calib": bool(abs(q.mean() - y[te].mean()) <= TOL_CALIB),
                 "slice": all(gaps[k] <= tol[k] for k in slices),
                 "directional": directional(offline, X[te], 2, 2),
                 "consistency": float(np.max(np.abs(s - q))) < 1e-9}
        hl = slices["highlands"]
        out[name] = {"auc": float(auc), "mean": float(q.mean()), "gaps": gaps, "tol": tol, "tests": tests,
                     "true_gap_highlands": float(q[hl].mean() - p[te][hl].mean()),
                     "serve_true_auc": true_auc(s, p[te]),
                     "serve_profit": F.expected_profit(p[te], s > be, F.VALUE, F.COST, F.SAVE)}
    out["observed_rate"] = float(y[te].mean())
    out["slice_rates"] = {k: float(y[te][m].mean()) for k, m in slices.items()}
    return out


# ---------------------------------------------- 4. continuous training under drift of known speed
def drift_month(t: int, n: int = 1000, seed: int = 0, broken: tuple = ()) -> tuple:
    """Customers of month t: P01 feature rows drawn with replacement, with known drift. Covariate drift: days since
    login grow by 0.3 day a month. Concept drift: the support-call coefficient falls from 0.35 by 0.0125 a month and the
    intercept rises from -1.2 by 0.025 a month. Returns features, recorded labels and true probabilities. In a month
    listed in `broken`, a label-pipeline fault records only half of the churners."""
    F, X0, _, _ = _p01()
    rng = np.random.default_rng([seed, t + 100])
    X = X0[rng.integers(0, len(X0), n)].copy()
    X[:, 3] += 0.3 * t
    z = (-1.2 + 0.025 * t - 0.04 * X[:, 1] + (0.35 - 0.0125 * t) * X[:, 2] - 0.5 * X[:, 4] + 0.03 * X[:, 3]
         + 0.4 * X[:, 5])
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    if t in broken:
        y = y * (rng.random(n) < 0.5)
    return X, y, p


POLICIES = ("static", "manual", "monthly", "gated", "triggered")


def ct_experiment(months: int = 24, seed: int = 0, broken: tuple = (14,), window: int = 3, delay: int = 2,
                  manual_every: int = 6, manual_lag: int = 1, gate: float = 0.05, trigger: float = 0.03) -> dict:
    """Run five retraining policies over `months` months of drifting customers. At the start of month t the labels of
    months up to t - `delay` are known. static: trained once at month 0. manual: retrained every `manual_every` months
    on data one month older (`manual_lag`). monthly: retrained every month on the last `window` labelled months.
    gated: as monthly, but a data-validation gate drops a month whose churn rate differs by more than `gate` from the
    mean of the last three months that passed (see `gate_passes`). triggered: retrained (with the gate) only when
    the deployed model's mean score on the newest labelled month misses the observed rate by more than `trigger`. Every
    model is a logistic regression on the six features. Returns, per policy, the expected profit of each month (true probabilities, offer cost 100) and the
    number of retrainings, and the oracle's profit."""
    F = _p01()[0]
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    data = {t: drift_month(t, seed=seed, broken=broken) for t in range(-window - delay - manual_lag, months)}

    passed = gate_passes({t: float(d[1].mean()) for t, d in data.items()}, gate)

    def fit(last, use_gate):
        ts = [t for t in range(last - window + 1, last + 1)]
        if use_gate:
            ts = [t for t in ts if t in passed]
        Xs = np.vstack([data[t][0] for t in ts])
        ys = np.concatenate([data[t][1] for t in ts])
        return F.fit_lr(Xs, ys)

    out = {"oracle": [F.expected_profit(data[t][2], data[t][2] > be, F.VALUE, F.COST, F.SAVE) for t in range(months)]}
    for pol in POLICIES:
        model, n_fit, profit = None, 0, []
        for t in range(months):
            last = t - delay
            if pol == "static":
                refit = model is None
            elif pol == "manual":
                refit = model is None or t % manual_every == 0
                last -= manual_lag if t > 0 else 0
            elif pol in ("monthly", "gated"):
                refit = True
            else:
                Xl, yl, _ = data[last]
                refit = model is None or abs(model.predict_proba(Xl)[:, 1].mean() - yl.mean()) > trigger
            if refit:
                model = fit(last, pol in ("gated", "triggered"))
                n_fit += 1
            Xt, _, pt = data[t]
            profit.append(F.expected_profit(pt, model.predict_proba(Xt)[:, 1] > be, F.VALUE, F.COST, F.SAVE))
        out[pol] = {"profit": profit, "fits": n_fit}
    out["rate"] = [float(data[t][2].mean()) for t in range(months)]
    return out


def ct_summary(seeds: int = 20, **kw) -> dict:
    """`ct_experiment` averaged over `seeds` seeds: total expected profit over the period, the shortfall against the
    oracle, the mean number of retrainings, and the mean monthly profit of every policy (for the figure)."""
    runs = [ct_experiment(seed=s, **kw) for s in range(seeds)]
    oracle = np.mean([r["oracle"] for r in runs], axis=0)
    out = {"oracle_total": float(oracle.sum()), "oracle": oracle.tolist(),
           "rate_first": float(np.mean([r["rate"][0] for r in runs])),
           "rate_last": float(np.mean([r["rate"][-1] for r in runs]))}
    for pol in POLICIES:
        prof = np.mean([r[pol]["profit"] for r in runs], axis=0)
        out[pol] = {"total": float(prof.sum()), "short": float(oracle.sum() - prof.sum()),
                    "fits": float(np.mean([r[pol]["fits"] for r in runs])), "monthly": prof.tolist()}
    return out


# ---------------------------------------------- 5. packaging: layer order and rebuild cost
LAYERS = {"base": 80, "deps": 900, "code": 5, "model": 40}   # MB, illustrative


def rebuild_mb(order, changed):
    """Megabytes rebuilt when the layers in `changed` change: the first changed layer and every layer after it."""
    first = min(order.index(c) for c in changed)
    return sum(LAYERS[x] for x in order[first:])


def rebuild_month(order, commits: int = 40, model_updates: int = 4, dep_updates: int = 1) -> int:
    """Megabytes rebuilt in a month of `commits` code changes, `model_updates` new models and `dep_updates`
    dependency changes, each rebuilt separately."""
    return (commits * rebuild_mb(order, ["code"]) + model_updates * rebuild_mb(order, ["model"])
            + dep_updates * rebuild_mb(order, ["deps"]))


# ---------------------------------------------- 6. orchestration: caching, critical path, retries
STEPS = ["extract", "validate", "features", "train", "baseline", "evaluate", "slices", "calibration", "register"]
DEPS = {"extract": [], "validate": ["extract"], "features": ["validate"], "train": ["features"],
        "baseline": ["features"], "evaluate": ["train", "baseline"], "slices": ["evaluate"],
        "calibration": ["evaluate"], "register": ["slices", "calibration"]}
TIME = {"extract": 20, "validate": 5, "features": 30, "train": 60, "baseline": 10, "evaluate": 10, "slices": 10,
        "calibration": 5, "register": 1}                                            # minutes, illustrative


def pipeline_example() -> dict:
    """Serial time, critical path, and the steps (and serial minutes) rerun when only the training configuration
    changes."""
    rerun = plan_run(STEPS, DEPS, {"train"})
    return {"serial": sum(TIME.values()), "critical": critical_path(STEPS, DEPS, TIME), "rerun": rerun,
            "rerun_serial": sum(TIME[s] for s in rerun),
            "rerun_critical": critical_path([s for s in STEPS if s in rerun],
                                            {s: [d for d in DEPS[s] if d in rerun] for s in rerun}, TIME)}


def retry_sim(times, q: float, retry_step: bool, n: int = 200_000, seed: int = 0) -> float:
    """Simulated mean run time of `expected_time`'s two strategies."""
    rng = np.random.default_rng(seed)
    times = np.asarray(times, float)
    if retry_step:
        attempts = rng.geometric(1 - q, size=(n, len(times)))
        return float((attempts * times).sum(1).mean())
    total = np.zeros(n)
    active = np.ones(n, bool)
    while active.any():
        fails = rng.random((active.sum(), len(times))) < q
        first = np.where(fails.any(1), fails.argmax(1), len(times) - 1)
        spent = np.cumsum(times)[first]
        idx = np.flatnonzero(active)
        total[idx] += spent
        active[idx[~fails.any(1)]] = False
    return float(total.mean())


# ---------------------------------------------- figure coordinates
def selection_points() -> dict:
    r = selection_experiment()
    ks = [k for k in r if isinstance(k, int)]
    return {"val": [(k, round(r[k]["val"], 3)) for k in ks], "true": [(k, round(r[k]["true"], 3)) for k in ks]}


def ct_points(policies=("static", "manual", "gated")) -> dict:
    """Monthly shortfall against the oracle (dollars, mean over seeds), rounded, for the figure."""
    r = ct_summary()
    return {pol: [(t, round(o - v)) for t, (o, v) in enumerate(zip(r["oracle"], r[pol]["monthly"]))]
            for pol in policies}


def slice_sample_size(rate: float, gap: float, se: float = 3.0) -> float:
    """Customers a slice needs so that a calibration gap of `gap` is `se` standard errors of the slice's churn rate:
    se * sqrt(rate * (1 - rate) / n) <= gap  <=>  n >= se**2 * rate * (1 - rate) / gap**2."""
    return se ** 2 * rate * (1 - rate) / gap ** 2


def gate_passes(rates: dict, gate: float = 0.05, k: int = 3) -> set:
    """Months that pass the data gate. `rates` maps a month to its recorded churn rate. A month passes when its rate is
    within `gate` of the mean rate of the last `k` months that passed; the first month is taken as passed. A rejected
    month never enters the reference, so a healthy month that follows a broken one is kept."""
    months = sorted(rates)
    passed = [months[0]]
    for t in months[1:]:
        ref = sum(rates[u] for u in passed[-k:]) / len(passed[-k:])
        if abs(rates[t] - ref) <= gate:
            passed.append(t)
    return set(passed)
