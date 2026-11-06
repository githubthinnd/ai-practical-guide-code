"""Designing AI system architecture (chapter: Designing AI System Architecture).

Every experiment has a known answer. Availability, freshness, routing and queueing are computed in closed form and
checked by an independent simulation. The P01 experiments use the generator's true churn probabilities (see
aiguide.framing), so the effect of a retention campaign and the expected profit of a policy are known exactly. All
prices, rates and service times are illustrative assumptions stated in the chapter. Requires numpy; the P01
experiments also need scikit-learn.
"""
import heapq
import math

import numpy as np


# ---------------------------------------------- listings
def series(*avail):
    """Availability of components that must all be up."""
    return math.prod(avail)


def redundant(a, copies):
    """Availability of `copies` independent replicas, each up
    with probability `a`: down only if every copy is down."""
    return 1 - (1 - a) ** copies


def in_time(period, lag, window):
    """Share of interventions made in time when a job runs
    every `period` hours and takes `lag` hours. The customer
    acts an exponential time (mean `window`) after the event;
    the event waits uniformly in [0, period) for the next run.
    """
    late = math.exp(-lag / window)
    if period == 0:
        return late
    x = period / window
    return late * (1 - math.exp(-x)) / x


def campaign_effect(churn, contacted, holdout):
    """Relative fall in churn caused by the campaign: eligible
    customers who were contacted against the random holdout
    of eligible customers who were not."""
    treated = churn[contacted].mean()
    control = churn[holdout].mean()
    return 1 - treated / control


def phi(z):
    """Standard normal distribution function."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def router(tau, sep, hard, acc, cost):
    """Accuracy and mean cost per query of a router that sends
    a query to the large model when its difficulty score is
    above `tau`. Scores are N(0, 1) for easy and N(sep, 1)
    for hard queries; acc[m][k] is the accuracy of model m on
    kind k; cost = (router, small, large)."""
    up = {"easy": 1 - phi(tau), "hard": 1 - phi(tau - sep)}
    share = {"easy": 1 - hard, "hard": hard}
    accuracy, large = 0.0, 0.0
    for k in ("easy", "hard"):
        mix = up[k] * acc["large"][k]
        mix += (1 - up[k]) * acc["small"][k]
        accuracy += share[k] * mix
        large += share[k] * up[k]
    mean_cost = cost[0] + large * cost[2]
    mean_cost += (1 - large) * cost[1]
    return accuracy, mean_cost, large


def erlang_c(c, lam, mu):
    """Probability that a request has to wait in an M/M/c
    queue: Poisson arrivals at rate `lam`, c servers, each
    serving at rate `mu` (requires lam < c * mu)."""
    a = lam / mu                      # offered load
    top = a ** c / math.factorial(c) / (1 - a / c)
    rest = sum(a ** k / math.factorial(k) for k in range(c))
    return top / (rest + top)


def response_tail(t, c, lam, mu):
    """P(response time > t) in M/M/c: with probability
    erlang_c an exponential wait at rate c*mu - lam, then an
    exponential service at rate mu."""
    w, r = erlang_c(c, lam, mu), c * mu - lam
    if math.isclose(r, mu):
        both = (1 + mu * t) * math.exp(-mu * t)
    else:
        both = r * math.exp(-mu * t) - mu * math.exp(-r * t)
        both /= r - mu
    return (1 - w) * math.exp(-mu * t) + w * both


# ---------------------------------------------- 1. requirements: availability and error budgets
MONTH_MINUTES = 30 * 24 * 60
CHAIN = {"gateway": 0.9995, "retrieval": 0.999, "llm_api": 0.995, "guardrail": 0.999}


def availability_example() -> dict:
    """Availability of the assistant chain, with one LLM provider and with two independent providers behind a
    fallback, and the downtime per 30-day month."""
    one = series(*CHAIN.values())
    two_llm = redundant(CHAIN["llm_api"], 2)
    two = series(CHAIN["gateway"], CHAIN["retrieval"], two_llm, CHAIN["guardrail"])
    corr = series(CHAIN["gateway"], CHAIN["retrieval"], correlated_fallback(CHAIN["llm_api"]), CHAIN["guardrail"])
    return {"one": one, "two_llm": two_llm, "two": two, "two_corr": corr, "down_one": (1 - one) * MONTH_MINUTES,
            "down_two": (1 - two) * MONTH_MINUTES, "budget_995": (1 - 0.995) * MONTH_MINUTES}


def correlated_fallback(a: float = 0.995, common: float = 0.5) -> float:
    """Availability of two providers when a share `common` of each provider's downtime comes from a cause they share
    (both down together); the rest fails independently."""
    q = 1 - a
    q_common = common * q
    r = (q - q_common) / (1 - q_common)       # own-cause downtime, so that each provider is still down with prob. q
    return 1 - q_common - (1 - q_common) * r ** 2


def correlated_fallback_sim(a: float = 0.995, common: float = 0.5, n: int = 2_000_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    q = 1 - a
    shared = rng.random(n) < common * q
    own = (rng.random((n, 2)) < (1 - common) * q / (1 - common * q)).all(1)
    return float(1 - (shared | own).mean())


# ---------------------------------------------- 2. batch, online and streaming prediction
POLICIES = {"daily": (24.0, 2.0), "hourly": (1.0, 0.25), "stream": (0.0, 1 / 60)}   # (period h, lag h)
WINDOW = 48.0                                                                        # mean hours from event to action


def freshness_experiment(window: float = WINDOW, n: int = 400_000, seed: int = 0, customers: int = 500_000,
                         events_per_day: int = 5_000) -> dict:
    """For each policy: the share of interventions made before the customer acts, in closed form (`in_time`) and by
    simulating `n` events at uniform times over a year, and the number of predictions computed per day when every
    customer is rescored at each run (`full`) or only customers with a new event (`incremental`)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 365 * 24, n)
    act = t + rng.exponential(window, n)
    out = {}
    for name, (period, lag) in POLICIES.items():
        run = t if period == 0 else np.ceil(t / period) * period    # next run at or after the event
        decided = run + lag
        runs = 24 / period if period else None
        out[name] = {"formula": in_time(period, lag, window), "simulated": float((decided < act).mean()),
                     "mean_delay": float((decided - t).mean()),
                     "full": customers * runs if runs else events_per_day, "incremental": events_per_day}
    return out


# ---------------------------------------------- 3. feedback loops in the reference architecture
def _p01():
    from aiguide import framing as F
    return F, *F.p01_arrays()


def feedback_experiment(seed: int = 0, holdout: float = 0.1) -> dict:
    """One campaign period on the P01 customers. A logistic model trained on a period without campaign marks the
    customers above break-even as eligible; a random `holdout` share of them is not contacted. Outcomes are drawn from
    the true probabilities, a contacted customer's churn probability being multiplied by 1 - SAVE. Returns the true
    effect (SAVE), the naive comparison contacted vs not contacted, the holdout estimate, and what a model retrained on
    the campaign period predicts (mean prediction, share contacted, expected profit)."""
    F, X, _, p = _p01()
    rng = np.random.default_rng(seed)
    n = len(p)
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    y0 = (rng.random(n) < p).astype(int)
    q0 = F.fit_lr(X, y0).predict_proba(X)[:, 1]
    eligible = q0 > be
    hold = eligible & (rng.random(n) < holdout)
    contacted = eligible & ~hold
    y1 = (rng.random(n) < p * (1 - F.SAVE * contacted)).astype(int)
    q1 = F.fit_lr(X, y1).predict_proba(X)[:, 1]
    profit = lambda c: F.expected_profit(p, c, F.VALUE, F.COST, F.SAVE)
    return {"true": F.SAVE, "eligible": float(eligible.mean()), "holdout_n": int(hold.sum()),
            "naive": float(campaign_effect(y1, contacted, ~contacted)),
            "rate_contacted": float(y1[contacted].mean()), "rate_not": float(y1[~contacted].mean()),
            "holdout_est": float(campaign_effect(y1, contacted, hold)),
            "rate_hold": float(y1[hold].mean()),
            "true_rate": float(p.mean()), "pred_before": float(q0.mean()), "pred_after": float(q1.mean()),
            "share_before": float((q0 > be).mean()), "share_after": float((q1 > be).mean()),
            "profit_before": profit(q0 > be), "profit_after": profit(q1 > be),
            "holdout_cost": profit(contacted | hold) - profit(contacted)}


def feedback_seeds(seeds: int = 50, holdout: float = 0.1) -> dict:
    """Holdout and naive estimates of the campaign effect over many seeds: mean, standard deviation, and the share of
    seeds whose 95% normal interval around the holdout estimate (delta method) covers the true effect."""
    est, naive, cover = [], [], 0
    F, X, _, p = _p01()
    for s in range(seeds):
        r = feedback_experiment(s, holdout)
        est.append(r["holdout_est"])
        naive.append(r["naive"])
        # delta-method standard error of 1 - a/b with a, b independent proportions
        a, b = r["rate_contacted"], r["rate_hold"]
        n_t = round(r["eligible"] * len(p)) - r["holdout_n"]
        se = (a / b) * math.sqrt((1 - a) / (a * n_t) + (1 - b) / (b * r["holdout_n"]))
        cover += abs(r["holdout_est"] - r["true"]) <= 1.96 * se
    return {"mean": float(np.mean(est)), "sd": float(np.std(est, ddof=1)), "naive_mean": float(np.mean(naive)),
            "naive_max": float(np.max(naive)), "coverage": cover / seeds}


# ---------------------------------------------- 4. routing, caching and guardrails
ACC = {"small": {"easy": 0.95, "hard": 0.40}, "large": {"easy": 0.97, "hard": 0.85}}
COSTS = (0.1, 1.0, 10.0)                       # router, small model, large model (cost units per query)
SEP, HARD = 2.0, 0.3


def router_frontier(taus=(-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)) -> dict:
    """Closed-form (cost, accuracy) of the router for several thresholds, and the two single-model endpoints."""
    pts = [router(t, SEP, HARD, ACC, COSTS) for t in taus]
    small = sum(s * ACC["small"][k] for k, s in (("easy", 1 - HARD), ("hard", HARD)))
    large = sum(s * ACC["large"][k] for k, s in (("easy", 1 - HARD), ("hard", HARD)))
    return {"taus": list(taus), "points": pts, "small": (small, COSTS[1]), "large": (large, COSTS[2])}


def router_sim(tau: float = 1.0, n: int = 400_000, seed: int = 0) -> dict:
    """Simulate the router on `n` queries: kind, score, route, correctness."""
    rng = np.random.default_rng(seed)
    hard = rng.random(n) < HARD
    score = rng.normal(0, 1, n) + SEP * hard
    big = score > tau
    p_ok = np.where(big, np.where(hard, ACC["large"]["hard"], ACC["large"]["easy"]),
                    np.where(hard, ACC["small"]["hard"], ACC["small"]["easy"]))
    ok = rng.random(n) < p_ok
    cost = COSTS[0] + np.where(big, COSTS[2], COSTS[1])
    return {"accuracy": float(ok.mean()), "cost": float(cost.mean()), "large": float(big.mean())}


def cache_p95(hit: float, miss_quantile_fn) -> float:
    """p95 latency of a cache with hit rate `hit` (hits take ~0): the (0.95 - hit) / (1 - hit) quantile of misses."""
    if hit >= 0.95:
        return 0.0
    return miss_quantile_fn((0.95 - hit) / (1 - hit))


def cache_example(hit: float = 0.4, median: float = 2.0, sigma: float = 0.5, n: int = 400_000, seed: int = 0) -> dict:
    """Miss latency lognormal (median seconds, sigma); hits take 0.01 s. p95 without cache, with cache (formula and
    simulation), and the mean latency with and without cache."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf
    q = lambda u: median * math.exp(sigma * z(u))
    rng = np.random.default_rng(seed)
    miss = median * np.exp(sigma * rng.normal(size=n))
    hits = rng.random(n) < hit
    lat = np.where(hits, 0.01, miss)
    return {"p95_none": q(0.95), "p95_cache": cache_p95(hit, q), "level": (0.95 - hit) / (1 - hit),
            "p95_sim": float(np.quantile(lat, 0.95)), "mean_none": median * math.exp(sigma ** 2 / 2),
            "mean_cache": hit * 0.01 + (1 - hit) * median * math.exp(sigma ** 2 / 2), "mean_sim": float(lat.mean())}


def guardrail_example(fpr=(0.02, 0.02), miss=(0.10, 0.20)) -> dict:
    """Input and output filters in series, independent errors: share of legitimate requests blocked by at least one
    filter, share of harmful requests that pass both."""
    return {"blocked": 1 - math.prod(1 - f for f in fpr), "passed": math.prod(miss)}


# ---------------------------------------------- 5. latency, cost and reliability
LAM, MU = 100.0, 20.0                           # requests per second; one replica serves 20 per second (50 ms mean)


def p95(c: int, lam: float = LAM, mu: float = MU, level: float = 0.95) -> float:
    """Response-time quantile of M/M/c by bisection on `response_tail`."""
    lo, hi = 0.0, 1.0
    while response_tail(hi, c, lam, mu) > 1 - level:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if response_tail(mid, c, lam, mu) > 1 - level else (lo, mid)
    return (lo + hi) / 2


def simulate_queue(c: int, lam: float = LAM, mu: float = MU, n: int = 200_000, service: str = "exp",
                   seed: int = 0) -> np.ndarray:
    """First-come first-served queue with c servers: response times of `n` Poisson arrivals; service times exponential
    (mean 1/mu) or deterministic (exactly 1/mu)."""
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1 / lam, n))
    work = rng.exponential(1 / mu, n) if service == "exp" else np.full(n, 1 / mu)
    free = [0.0] * c
    out = np.empty(n)
    for i in range(n):
        start = max(arrive[i], heapq.heappop(free))
        heapq.heappush(free, start + work[i])
        out[i] = start + work[i] - arrive[i]
    return out


def capacity_table(replicas=(6, 7, 8, 10), warmup: int = 10_000) -> list:
    """For each number of replicas: utilization, P(wait), p95 (formula), p95 simulated with exponential and with
    deterministic service, in milliseconds."""
    rows = []
    for c in replicas:
        sim = {s: float(np.quantile(simulate_queue(c, service=s)[warmup:], 0.95)) * 1000 for s in ("exp", "det")}
        rows.append({"c": c, "rho": LAM / (c * MU), "wait": erlang_c(c, LAM, MU), "p95": p95(c) * 1000,
                     "sim_exp": sim["exp"], "sim_det": sim["det"]})
    return rows


def pooling_points(rhos=(0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95), mu: float = MU) -> dict:
    """p95 response time (ms) against utilization for one replica and for a pool of eight, same per-replica speed."""
    return {c: [(r, round(p95(c, r * c * mu, mu) * 1000)) for r in rhos] for c in (1, 8)}


def fanout(q: float = 0.01, k: int = 100, n: int = 100_000, seed: int = 0) -> dict:
    """A request waits for k leaves, each slow with probability q. Share of slow requests (formula and simulation over
    n requests), and with every leaf call sent to two replicas (slow only if both are)."""
    rng = np.random.default_rng(seed)
    slow = (rng.random((n, k)) < q).any(1).mean()
    both = ((rng.random((n, k)) < q) & (rng.random((n, k)) < q)).any(1).mean()
    return {"formula": 1 - (1 - q) ** k, "simulated": float(slow), "hedged": 1 - (1 - q * q) ** k,
            "hedged_sim": float(both)}


# ---------------------------------------------- 6. technical debt: a stale threshold
def cace_experiment(seed: int = 0) -> dict:
    """Changing anything changes everything: the downstream campaign contacts customers whose score exceeds the
    break-even 0.139, a threshold that assumes calibrated probabilities. v1 uses two features; v2 uses all features but
    is trained with balanced class weights (better AUC, inflated probabilities); v3 uses all features, unweighted.
    AUC on the 1500 test customers, mean score, share contacted and expected profit (true probabilities)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F, X, y, p = _p01()
    tr, te = F.split(len(y), seed)
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    cols = [2, 4]
    q = {"v1": F.fit_lr(X[tr][:, cols], y[tr]).predict_proba(X[te][:, cols])[:, 1],
         "v2": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
         .fit(X[tr], y[tr]).predict_proba(X[te])[:, 1],
         "v3": F.fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]}
    out = {"break_even": be, "true_rate": float(p[te].mean())}
    for k, s in q.items():
        c = s > be
        out[k] = {"auc": float(roc_auc_score(y[te], s)), "mean": float(s.mean()), "share": float(c.mean()),
                  "profit": F.expected_profit(p[te], c, F.VALUE, F.COST, F.SAVE)}
    return out


# ---------------------------------------------- 7. back-of-the-envelope estimates for a design document
def assistant_estimate(conversations: int = 20_000, turns: int = 4, tokens_in: int = 1_500, tokens_out: int = 300,
                       hours: float = 10, peak: float = 3, latency: float = 4.0, price_in: float = 3.0,
                       price_out: float = 15.0, days: int = 30) -> dict:
    """Peak requests per second, concurrent requests at peak (Little's law), tokens and monthly cost (USD, prices per
    million tokens) of an LLM support assistant."""
    calls = conversations * turns
    rps = calls / (hours * 3600) * peak
    cost_day = calls * (tokens_in * price_in + tokens_out * price_out) / 1e6
    return {"calls": calls, "avg_rps": calls / (hours * 3600), "peak_rps": rps, "concurrent": rps * latency,
            "tokens_day": calls * (tokens_in + tokens_out), "cost_day": cost_day, "cost_month": cost_day * days,
            "per_call": cost_day / calls}


def scoring_estimate(customers: int = 500_000, features: int = 6, bytes_per: int = 8, rows_per_second: int = 100_000,
                     days: int = 365) -> dict:
    """Nightly batch scoring of every customer: feature bytes per run, minutes of compute per run, and the size of a
    year of stored scores (customer id, score, date: 16 bytes per row)."""
    return {"bytes": customers * features * bytes_per, "seconds": customers / rows_per_second,
            "year_bytes": customers * 16 * days}
