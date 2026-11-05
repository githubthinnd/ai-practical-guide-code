"""From business problems to AI problems (chapter: From Business Problems to AI Problems).

The P01 customers are generated from a known logistic model, so every customer's true churn probability is known. With a
stated (illustrative) retention economics, the expected profit of any targeting policy can then be computed exactly,
without sampling noise: the experiments compare policies, metrics, baselines, data sizes and project plans against
that known answer. Requires numpy and scikit-learn.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def expected_profit(p, contact, value, cost, save):
    """Expected profit of a retention campaign: a contacted
    customer who would churn (probability p) is kept with
    probability `save`, worth `value`; every contact costs
    `cost`."""
    p, contact = np.asarray(p), np.asarray(contact, bool)
    return float(np.sum(contact * (save * p * value - cost)))


def break_even(value, cost, save):
    """Smallest churn probability worth contacting: the
    expected gain save * p * value equals the cost."""
    return cost / (save * value)


def staged_value(stages, payoff):
    """Expected value of a project run as gated stages
    (cost, probability of passing): stop at the first
    failure, collect `payoff` if every stage passes."""
    ev = payoff
    for cost, p in reversed(stages):
        ev = -cost + p * ev
    return ev


# ---------------------------------------------- P01 with the generator's truth
VALUE, COST, SAVE = 2400.0, 100.0, 0.3        # thousand dong: customer value over a year, cost of an offer, save rate


def p01_arrays():
    """Features (log spend, tenure, calls, login filled with 30, plan, highlands), observed churn and the generator's
    true churn probability for every P01 customer."""
    from aiguide.datasets import PLANS, p01_churn
    rows = p01_churn()
    X = np.array([[math.log(r["monthly_spend"]), r["tenure_months"], r["support_calls_90d"],
                   r["days_since_login"] if r["days_since_login"] is not None else 30, PLANS.index(r["plan"]),
                   float(r["region"] == "highlands")] for r in rows])
    z = -1.2 - 0.04 * X[:, 1] + 0.35 * X[:, 2] - 0.5 * X[:, 4] + 0.03 * X[:, 3] + 0.4 * X[:, 5]
    y = np.array([r["churn"] for r in rows])
    return X, y, 1 / (1 + np.exp(-z))


def split(n, seed=0, test=1500):
    idx = np.random.default_rng(seed).permutation(n)
    return idx[test:], idx[:test]


def fit_lr(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)


# ---------------------------------------------- 1--3. policies, metrics and baselines
def policy_experiment(cost: float = COST, seed: int = 0) -> dict:
    """Expected profit (thousand dong, true probabilities) on 1500 test customers of: doing nothing, contacting
    everyone, a rule (3 or more support calls), a logistic-regression model contacting customers whose predicted
    probability exceeds the break-even, and the oracle (true probability above break-even). Also the share contacted
    and the precision (mean true churn probability) among those contacted."""
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    m = fit_lr(X[tr], y[tr])
    q = m.predict_proba(X[te])[:, 1]
    be = break_even(VALUE, cost, SAVE)
    pt = p[te]
    policies = {"nothing": np.zeros(len(te), bool), "everyone": np.ones(len(te), bool), "rule": X[te][:, 2] >= 3,
                "model": q > be, "oracle": pt > be}
    out = {"break_even": be, "base_rate": float(pt.mean())}
    for k, c in policies.items():
        out[k] = {"profit": expected_profit(pt, c, VALUE, cost, SAVE), "share": float(c.mean()),
                  "precision": float(pt[c].mean()) if c.any() else 0.0}
    return out


MODELS = {"plan": [4], "login": [3], "calls+plan": [2, 4], "tenure+calls": [1, 2]}


def metric_experiment(capacity: float = 0.05, seed: int = 0) -> dict:
    """Logistic models on subsets of features (`MODELS`): test AUC, precision (mean true churn probability) among the
    top `capacity` share by score (the call centre's capacity), and the expected profit of contacting that top share."""
    from sklearn.metrics import roc_auc_score
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    k = int(capacity * len(te))
    out = {"k": k}
    for name, cols in MODELS.items():
        m = fit_lr(X[tr][:, cols], y[tr])
        q = m.predict_proba(X[te][:, cols])[:, 1]
        top = np.argsort(-q, kind="stable")[:k]
        c = np.zeros(len(te), bool)
        c[top] = True
        out[name] = {"auc": float(roc_auc_score(y[te], q)), "precision_top": float(p[te][c].mean()),
                     "profit_top": expected_profit(p[te], c, VALUE, COST, SAVE)}
    return out


# ---------------------------------------------- 4. feasibility: how much data
def learning_curve(sizes=(50, 100, 200, 500, 1000, 2000, 3500), reps: int = 20, seed: int = 0) -> dict:
    """Test AUC of logistic regression trained on random subsets of the 3500 training customers (mean over `reps`
    subsets), against the ceiling: the AUC of the true probabilities on the same 1500 test customers."""
    from sklearn.metrics import roc_auc_score
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        aucs = []
        for _ in range(reps if n < len(tr) else 1):
            idx = rng.choice(tr, n, replace=False)
            if y[idx].min() == y[idx].max():
                continue
            aucs.append(roc_auc_score(y[te], fit_lr(X[idx], y[idx]).predict_proba(X[te])[:, 1]))
        rows.append((n, float(np.mean(aucs))))
    return {"rows": rows, "ceiling": float(roc_auc_score(y[te], p[te]))}


def power_law_fit(rows, ceiling):
    """Fit ceiling - AUC(n) = a n^(-b) by least squares on the log scale; return a, b and the n at which the gap is
    predicted to fall to 0.01."""
    n = np.array([r[0] for r in rows], float)
    gap = np.array([ceiling - r[1] for r in rows])
    b, loga = np.polyfit(np.log(n), np.log(gap), 1)
    a, b = math.exp(loga), -b
    return {"a": a, "b": b, "n_for_0.01": (a / 0.01) ** (1 / b)}


# ---------------------------------------------- 5. buy, build or integrate
def cost_curve(volumes=(1e5, 5e5, 1e6, 2e6, 5e6), api=0.02, fixed=30_000.0, marginal=0.004) -> dict:
    """Monthly cost in USD (illustrative prices): an API at `api` per request, or self-hosting at `fixed` per month
    plus `marginal` per request; and the break-even volume fixed / (api - marginal)."""
    return {"rows": [(v, api * v, fixed + marginal * v) for v in volumes], "break_even": fixed / (api - marginal)}


# ---------------------------------------------- 6. planning under uncertainty
STAGES = [(50.0, 0.7), (200.0, 0.5), (300.0, 0.8)]   # (cost, probability of passing): data check, prototype, adoption
PAYOFF = 1500.0


def planning_experiment(sims: int = 200_000, seed: int = 0) -> dict:
    """Expected value of the project when every stage is paid up front versus run as gated stages, closed form and
    simulation; and the gated value when the stages are run in the reverse order."""
    rng = np.random.default_rng(seed)
    p_all = math.prod(p for _, p in STAGES)
    upfront = p_all * PAYOFF - sum(c for c, _ in STAGES)
    gated = staged_value(STAGES, PAYOFF)
    passed = rng.random((sims, len(STAGES))) < np.array([p for _, p in STAGES])
    reached = np.cumprod(np.c_[np.ones(sims, bool), passed[:, :-1]], axis=1)
    spent = (reached * np.array([c for c, _ in STAGES])).sum(1)
    sim = float((passed.all(1) * PAYOFF - spent).mean())
    return {"upfront": upfront, "gated": gated, "gated_sim": sim, "reverse": staged_value(STAGES[::-1], PAYOFF),
            "p_success": p_all}


# ---------------------------------------------- figure coordinates
def curve_points() -> dict:
    r = learning_curve()
    return {"auc": [(n, round(a, 3)) for n, a in r["rows"]], "ceiling": round(r["ceiling"], 3)}
