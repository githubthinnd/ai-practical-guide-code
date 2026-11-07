"""Monitoring, observability and continuous improvement (chapter: Monitoring, Observability and Continuous Improvement).

Every experiment runs on the P01 customers with a mechanism set by hand: the true churn probabilities, the kind and speed of
the drift, the serving bug, the feedback rates of users. So the right answer (which monitor should fire, and when) is known
before the experiment and the simulation is checked against it. Uses the P01 helpers of aiguide/framing.py. NumPy, SciPy and
scikit-learn in code/.venv.
"""
import math

import numpy as np


def psi(ref, cur, bins=10, floor=1e-4):
    """Population stability index of `cur` against `ref`,
    on bins at the deciles of `ref`."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    e, a = np.maximum(e, floor), np.maximum(a, floor)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_stat(ref, cur):
    """Largest gap between the two empirical CDFs."""
    grid = np.sort(np.concatenate([ref, cur]))
    f_ref = np.searchsorted(np.sort(ref), grid, "right") / len(ref)
    f_cur = np.searchsorted(np.sort(cur), grid, "right") / len(cur)
    return float(np.max(np.abs(f_ref - f_cur)))


def calibration_z(y, score):
    """Observed minus predicted positives, in standard errors
    of a calibrated model: large |z| means the slice is off."""
    gap = np.sum(y) - np.sum(score)
    return float(gap / math.sqrt(np.sum(score * (1 - score))))


def burn_rate(bad, total, slo):
    """How fast the error budget is spent: 1 means exactly
    the whole budget over the SLO window."""
    return (bad / total) / (1 - slo)


def trace_cost(spans, price_in, price_out):
    """Cost of one request from its LLM spans (prices per
    million tokens) and the latency of its critical path."""
    cost = sum(s["in"] * price_in + s["out"] * price_out
               for s in spans if s["kind"] == "llm") / 1e6
    end = max(s["start"] + s["dur"] for s in spans)
    return cost, end - min(s["start"] for s in spans)


# ---------------------------------------------- shared world: the P01 customers and their true probabilities
def _p01():
    from aiguide import framing as F
    return F, *F.p01_arrays()


def true_logit(X, t: int = 0, concept: float = 0.0):
    """The P01 generator's logit; `concept` lowers the support-call coefficient by that much a month."""
    return (-1.2 - 0.04 * X[:, 1] + (0.35 - concept * t) * X[:, 2] - 0.5 * X[:, 4] + 0.03 * X[:, 3]
            + 0.4 * X[:, 5])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def month(t: int, n: int = 5000, seed: int = 0, covariate: float = 0.0, concept: float = 0.0):
    """Customers scored in month t: P01 rows drawn with replacement. Covariate drift adds `covariate` days a month to
    days since login (the true model is unchanged, so p(y | x) is stable); concept drift lowers the support-call
    coefficient by `concept` a month (inputs unchanged). Returns features, labels and true probabilities."""
    F, X0, _, _ = _p01()
    rng = np.random.default_rng([seed, t + 1000])
    X = X0[rng.integers(0, len(X0), n)].copy()
    X[:, 3] += covariate * t
    p = sigmoid(true_logit(X, t, concept))
    return X, (rng.random(n) < p).astype(int), p


# ---------------------------------------------- 1. what to monitor: a slice bug that passed every offline test
SLICE_BIAS = 0.4          # the serving bug drops the highlands flag, whose true coefficient is 0.4


def slices(X):
    """20 slices: 3 plans x 3 tenure bands x 2 regions, plus the two regions alone. Index 19 is 'highlands'."""
    tenure = np.digitize(X[:, 1], [12, 36])
    out = [(X[:, 4] == pl) & (tenure == tb) & (X[:, 5] == rg) for pl in range(3) for tb in range(3) for rg in (0, 1)]
    return out + [X[:, 5] == 0, X[:, 5] == 1]


def slice_monitor(z_alarm: float, buggy: bool, months: int = 12, per_month: int = 5000, delay: int = 2,
                  seed: int = 0) -> dict:
    """Score `per_month` customers a month with the true probabilities (a perfectly calibrated model) or with the
    buggy model whose logit misses SLICE_BIAS for highlands customers. Labels of month m arrive at month m + delay.
    Each month, for each of the 20 slices, test the cumulative calibration of all labelled months with
    `calibration_z` and alarm when |z| > z_alarm. Returns the first alarm month of each slice (None if none)."""
    first = [None] * 20
    ys, ss, Xs = [], [], []
    for m in range(months):
        X, y, p = month(m, per_month, seed)
        s = sigmoid(true_logit(X) - SLICE_BIAS * X[:, 5]) if buggy else p
        ys.append(y), ss.append(s), Xs.append(X)
        lab = m - delay                      # newest month whose labels are known now
        if lab < 0:
            continue
        Y, S, XX = np.concatenate(ys[:lab + 1]), np.concatenate(ss[:lab + 1]), np.vstack(Xs[:lab + 1])
        for k, sl in enumerate(slices(XX)):
            if first[k] is None and abs(calibration_z(Y[sl], S[sl])) > z_alarm:
                first[k] = m
    return {"first": first}


def slice_table(zs=(2.0, 3.0, 4.0), seeds: int = 200) -> dict:
    """Per alarm threshold: the share of seeds with at least one false alarm in a year when the model is calibrated
    (20 slices, 10 monthly looks), and, for the buggy model, the median month the highlands slice alarms and the
    share of seeds in which it alarms by month 3."""
    out = {}
    for z in zs:
        false = [any(f is not None for f in slice_monitor(z, False, seed=s)["first"]) for s in range(seeds)]
        hit = [slice_monitor(z, True, seed=s)["first"][19] for s in range(seeds)]
        months = np.array([h if h is not None else 99 for h in hit])
        out[z] = {"false_year": float(np.mean(false)), "median_month": float(np.median(months)),
                  "by3": float(np.mean(months <= 3))}
    return out


def slice_bias_size(seed: int = 0) -> dict:
    """How large the bug is on average: highlands share, mean true and buggy probability in the slice."""
    X, _, p = month(0, 5000, seed)
    hl = X[:, 5] == 1
    s = sigmoid(true_logit(X) - SLICE_BIAS * X[:, 5])
    return {"share": float(hl.mean()), "true": float(p[hl].mean()), "buggy": float(s[hl].mean()),
            "per_month": float(hl.sum())}


def expected_z(months_labelled: int, per_month: float, true: float, buggy: float) -> float:
    """Expected calibration z of the highlands slice after `months_labelled` months (normal approximation)."""
    n = months_labelled * per_month
    return n * (true - buggy) / math.sqrt(n * buggy * (1 - buggy))


def independent_false_alarm(z: float, checks: int) -> float:
    """Chance of at least one false alarm among `checks` independent two-sided z tests."""
    one = math.erfc(z / math.sqrt(2))
    return 1 - (1 - one) ** checks


# ---------------------------------------------- 2. drift detection
def psi_null(n_ref: int, n_cur: int, bins: int = 10, reps: int = 2000, seed: int = 0) -> dict:
    """PSI between two samples of the same distribution (P01 log spend): mean and 95th percentile over `reps` draws,
    against the approximation E[PSI] ~ (bins - 1)(1/n_ref + 1/n_cur)."""
    from scipy import stats
    _, X, _, _ = _p01()
    rng = np.random.default_rng(seed)
    v = np.array([psi(rng.choice(X[:, 0], n_ref), rng.choice(X[:, 0], n_cur), bins) for _ in range(reps)])
    scale = 1 / n_ref + 1 / n_cur
    return {"mean": float(v.mean()), "theory": (bins - 1) * scale, "p95": float(np.quantile(v, 0.95)),
            "theory_p95": float(stats.chi2.ppf(0.95, bins - 1) * scale)}


HAND_REF = np.array([0.30, 0.40, 0.20, 0.10])     # reference bin shares of the hand example
HAND_CUR = np.array([0.20, 0.40, 0.25, 0.15])


def psi_hand() -> list:
    """Term by term PSI of the hand example."""
    return [float((a - e) * math.log(a / e)) for e, a in zip(HAND_REF, HAND_CUR)]


KS_REF = np.array([1.0, 3.0, 4.0, 7.0, 9.0])       # days since login, hand example
KS_CUR = np.array([2.0, 5.0, 8.0, 10.0, 12.0])


def ks_hand() -> dict:
    from scipy import stats
    r = stats.ks_2samp(KS_REF, KS_CUR, method="exact")
    return {"D": ks_stat(KS_REF, KS_CUR), "scipy_D": float(r.statistic), "p": float(r.pvalue)}


def ks_large_n(shift: float = 0.05, sizes=(1000, 10_000, 100_000), seed: int = 0) -> dict:
    """KS p-value and PSI when log spend shifts by `shift` (about 5% more spending) at growing sample sizes."""
    from scipy import stats
    _, X, _, _ = _p01()
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        ref, cur = rng.choice(X[:, 0], n), rng.choice(X[:, 0], n) + shift
        out[n] = {"p": float(stats.ks_2samp(ref, cur).pvalue), "psi": psi(ref, cur)}
    return out


def drift_scenarios(months=(0, 1, 3, 6, 12), covariate: float = 1.0, concept: float = 0.03, n: int = 5000,
                    seed: int = 0, delay: int = 2) -> dict:
    """A logistic model trained on month 0 scores months under covariate drift only and concept drift only. Per month:
    PSI of days since login and of the score against month 0, the calibration z of the month's labels (known `delay`
    months later), and the regret: the share of the oracle's expected profit lost by the model's decisions."""
    F, _, _, _ = _p01()
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    Xr, yr, _ = month(-1, n, seed + 1)
    model = F.fit_lr(Xr, yr)
    s_ref = model.predict_proba(Xr)[:, 1]
    out = {}
    for name, kw in (("covariate", {"covariate": covariate}), ("concept", {"concept": concept})):
        rows = {}
        for t in months:
            X, y, p = month(t, n, seed, **kw)
            s = model.predict_proba(X)[:, 1]
            orc = F.expected_profit(p, p > be, F.VALUE, F.COST, F.SAVE)
            got = F.expected_profit(p, s > be, F.VALUE, F.COST, F.SAVE)
            rows[t] = {"psi_login": psi(Xr[:, 3], X[:, 3]), "psi_score": psi(s_ref, s), "z": calibration_z(y, s),
                       "regret": (orc - got) / orc, "known_at": t + delay}
        out[name] = rows
    return out


# ---------------------------------------------- 3. LLM observability
TRACE = [  # one request of the support assistant; times in ms, tokens per LLM call
    {"name": "request", "kind": "root", "start": 0, "dur": 2950},
    {"name": "retrieve", "kind": "tool", "start": 20, "dur": 180},
    {"name": "plan", "kind": "llm", "start": 210, "dur": 640, "in": 2400, "out": 60},
    {"name": "order_api", "kind": "tool", "start": 860, "dur": 420},
    {"name": "answer", "kind": "llm", "start": 1290, "dur": 1650, "in": 3100, "out": 280},
]
PRICE_IN, PRICE_OUT = 0.50, 2.00                    # illustrative dollars per million tokens


def feedback_bias(quality: float = 0.8, rate_good: float = 0.02, rate_bad: float = 0.10) -> dict:
    """Share of thumbs-up among answers that received feedback, when unhappy users leave feedback more often."""
    up = quality * rate_good
    down = (1 - quality) * rate_bad
    return {"observed": up / (up + down), "feedback_rate": up + down}


def feedback_sim(quality: float = 0.8, rate_good: float = 0.02, rate_bad: float = 0.10, n: int = 100_000,
                 audit: int = 200, seed: int = 0) -> dict:
    """Simulated answers: the thumbs-up share among rated answers, and a random audit of `audit` answers with a
    95% normal interval."""
    rng = np.random.default_rng(seed)
    good = rng.random(n) < quality
    rated = rng.random(n) < np.where(good, rate_good, rate_bad)
    pick = rng.choice(n, audit, replace=False)
    q = good[pick].mean()
    half = 1.96 * math.sqrt(q * (1 - q) / audit)
    return {"observed": float(good[rated].mean()), "rated": int(rated.sum()), "audit": float(q),
            "low": float(q - half), "high": float(q + half)}


def cost_tail(n: int = 100_000, seed: int = 0) -> dict:
    """Cost per request of an assistant whose agent loop repeats (plan, tool) a geometric number of times: most
    requests make one round, a few loop many times. Mean, median, p99 and the share of cost from the top 1%."""
    rng = np.random.default_rng(seed)
    rounds = rng.geometric(0.6, n)                  # P(another round) = 0.4
    tokens_in = 2400 * rounds + 3100 + 300 * rounds * (rounds - 1) / 2   # context grows with each round
    tokens_out = 60 * rounds + 280
    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
    top = np.sort(cost)[-n // 100:]
    return {"mean": float(cost.mean()), "median": float(np.median(cost)), "p99": float(np.quantile(cost, 0.99)),
            "top1_share": float(top.sum() / cost.sum()), "max_rounds": int(rounds.max())}


# ---------------------------------------------- 4. feedback loops and retraining
FEEDBACK_POLICIES = ("frozen", "naive", "holdout", "aware")


def feedback_run(policy: str, periods: int = 8, seed: int = 0, hold: float = 0.1) -> dict:
    """Campaign periods on the P01 customers. Customers scored above break-even are eligible; a contacted customer's
    churn probability is multiplied by 1 - SAVE. After each period the model is retrained on that period's labels:
    frozen keeps the first model; naive fits all labels; holdout fits only a random `hold` share of all customers
    who are never contacted; aware adds 'contacted' as a feature and predicts with it set to 0. Returns per period the
    regret of the eligible set (share of the oracle's expected profit lost), the share eligible and the mean score."""
    F, X, _, p = _p01()
    n = len(p)
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    profit = lambda c: F.expected_profit(p, c, F.VALUE, F.COST, F.SAVE)
    oracle = profit(p > be)
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < p).astype(int)
    q = F.fit_lr(X, y).predict_proba(X)[:, 1]
    out = {"regret": [], "share": [], "mean": [], "holdout_cost": []}
    for _ in range(periods):
        elig = q > be
        out["regret"].append((oracle - profit(elig)) / oracle)
        out["share"].append(float(elig.mean()))
        out["mean"].append(float(q.mean()))
        hold_out = rng.random(n) < hold if policy == "holdout" else np.zeros(n, bool)
        contacted = elig & ~hold_out
        out["holdout_cost"].append((profit(elig) - profit(contacted)) / oracle)
        y = (rng.random(n) < p * (1 - F.SAVE * contacted)).astype(int)
        if policy == "naive":
            q = F.fit_lr(X, y).predict_proba(X)[:, 1]
        elif policy == "holdout":
            q = F.fit_lr(X[hold_out], y[hold_out]).predict_proba(X)[:, 1]
        elif policy == "aware":
            q = F.fit_lr(np.c_[X, contacted], y).predict_proba(np.c_[X, np.zeros(n)])[:, 1]
    return out


def feedback_table(seeds: int = 20, periods: int = 8) -> dict:
    """`feedback_run` averaged over seeds: regret per period, mean regret over periods 2..8, share eligible and mean
    score in period 2, and the holdout's own cost."""
    out = {}
    for pol in FEEDBACK_POLICIES:
        runs = [feedback_run(pol, periods, s) for s in range(seeds)]
        reg = np.mean([r["regret"] for r in runs], axis=0)
        out[pol] = {"regret": reg.tolist(), "mean_regret": float(reg[1:].mean()),
                    "share2": float(np.mean([r["share"][1] for r in runs])),
                    "mean2": float(np.mean([r["mean"][1] for r in runs])),
                    "holdout_cost": float(np.mean([np.mean(r["holdout_cost"]) for r in runs]))}
    return out


# ---------------------------------------------- 5. incident response
def login_missing():
    """True for the P01 customers whose days since login is missing (filled with 30 in the model's input)."""
    from aiguide.datasets import p01_churn
    return np.array([r["days_since_login"] is None for r in p01_churn()])


def null_rate_alarm(daily: int = 167, rate: float = 0.0464) -> dict:
    """A fill-value bug writes 0 instead of leaving days-since-login missing. A monitor alarms when a day has no
    missing value at all: false-alarm chance per normal day and per year; after the bug it alarms on the first day."""
    p0 = (1 - rate) ** daily
    return {"expected_missing": daily * rate, "false_day": p0, "false_year": 1 - (1 - p0) ** 365}


def fill_bug_cost(seed: int = 0) -> dict:
    """What the fill-value bug costs: customers with missing login get days = 0 (active) instead of 30 in the model's
    input, so their score falls. Share of customers affected, mean score change for them, and the regret per month."""
    F, X, _, p = _p01()
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    miss = login_missing()
    score_ok = sigmoid(true_logit(X))
    Xb = X.copy()
    Xb[miss, 3] = 0
    score_bug = sigmoid(true_logit(Xb))
    orc = F.expected_profit(p, score_ok > be, F.VALUE, F.COST, F.SAVE)
    bug = F.expected_profit(p, score_bug > be, F.VALUE, F.COST, F.SAVE)
    return {"share": float(miss.mean()), "score_ok": float(score_ok[miss].mean()),
            "score_bug": float(score_bug[miss].mean()), "regret": (orc - bug) / orc, "lost": orc - bug}
