"""Worked answers to the [C] exercises of the part "AI Engineering and MLOps" (Appendix E).

Each function computes the numbers printed in book/appendices/solutions/ai-engineering/{vi,en}.tex. Where an exercise
refers to a function of its chapter, the chapter's function is called (framing, dataeng, system_design, mlops, serving,
monitoring, genai_eval, model_opt). Pure Python except `model_optimization_c1`, which uses torch through
aiguide.model_opt.quantize, and the modules that import numpy at top level.
"""
import math


# ---------------------------------------------- problem framing
def problem_framing_c1(value=1800.0, cost=150.0, save=0.25, flagged=200, mean_p=0.4) -> dict:
    """Break-even probability, and the expected profit of contacting `flagged` customers whose mean churn probability
    is `mean_p` (profit is linear in p, so the mean is enough)."""
    from aiguide.framing import break_even, expected_profit
    per = save * mean_p * value - cost
    return {"p_star": break_even(value, cost, save), "per_contact": per,
            "profit": expected_profit([mean_p] * flagged, [True] * flagged, value, cost, save)}


def problem_framing_c2(api=0.005, fixed=8000.0, marginal=0.001, volumes=(1e6, 5e6)) -> dict:
    """Break-even volume and monthly cost of buying (API) and building (self-hosting) at each volume."""
    from aiguide.framing import cost_curve
    return cost_curve(volumes, api=api, fixed=fixed, marginal=marginal)


def problem_framing_c3(stages=((50.0, 0.7), (200.0, 0.5), (300.0, 1.0)), payoff=1500.0) -> dict:
    """Gated value when co-design makes the last stage certain; the most worth paying for co-design, either up front
    or as an extra cost of the last stage (paid only when that stage is reached)."""
    from aiguide.framing import PAYOFF, STAGES, staged_value
    base = staged_value(STAGES, PAYOFF)
    e3 = -stages[2][0] + stages[2][1] * payoff
    e2 = -stages[1][0] + stages[1][1] * e3
    e1 = staged_value(list(stages), payoff)
    reach3 = stages[0][1] * stages[1][1]
    return {"e3": e3, "e2": e2, "e1": e1, "base": base, "upfront_max": e1 - base,
            "reach3": reach3, "in_stage_max": (e1 - base) / reach3}


# ---------------------------------------------- data engineering
def data_engineering_c1(rows=5_000_000, cols=30, width=8, used=3, weeks=52) -> dict:
    """Bytes read by a query that uses `used` columns and filters one week: row layout (every byte), column layout
    (the used columns plus the date column for the filter), column layout partitioned by week (the used columns of
    one week only)."""
    row = rows * cols * width
    col = rows * (used + 1) * width
    part = rows * used * width / weeks
    return {"row": row, "col": col, "part": part, "row_over_part": row / part, "col_over_part": col / part}


WATERMARK_EVENTS = [(5, 8), (50, 55), (70, 75), (55, 90), (130, 131), (62, 140), (40, 150)]


def data_engineering_c2(delay=100, size=60) -> dict:
    """The chapter's seven events with a watermark delay of `delay` seconds: windows emitted, dropped events, and the
    windows still open (with their counts) at the end of the stream."""
    from aiguide.dataeng import window_counts
    emitted, dropped = window_counts(WATERMARK_EVENTS, size, delay)
    counts = {}
    for t, _ in WATERMARK_EVENTS:
        counts[int(t // size)] = counts.get(int(t // size), 0) + 1
    top = max(t for t, _ in WATERMARK_EVENTS)
    return {"emitted": emitted, "dropped": dropped, "open": counts, "watermark": top - delay,
            "first_close_event_time": size + delay}


def majority3(p1, p2, p3):
    """Probability that the majority of three independent binary annotators is right."""
    return p1 * p2 + p1 * p3 + p2 * p3 - 2 * p1 * p2 * p3


def data_engineering_c3() -> dict:
    return {"equal": majority3(0.9, 0.9, 0.9), "mixed": majority3(0.9, 0.6, 0.6),
            "mixed_pairs": 0.9 * 0.6 + 0.9 * 0.6 + 0.6 * 0.6, "mixed_triple": 2 * 0.9 * 0.6 * 0.6}


# ---------------------------------------------- ML system design
def ml_system_design_c1(lb=0.9999, server=0.999, store=0.998, minutes=30 * 24 * 60) -> dict:
    """Availability of the chain and minutes of downtime a month, without and with a duplicated feature store."""
    from aiguide.system_design import redundant, series
    a = series(lb, server, store)
    store2 = redundant(store, 2)
    b = series(lb, server, store2)
    return {"chain": a, "down": (1 - a) * minutes, "store2": store2, "chain2": b, "down2": (1 - b) * minutes}


def ml_system_design_c2(window=48.0) -> dict:
    """In-time share of a pipeline run every 6 hours taking 1 hour, against the nightly batch (24 h, 2 h)."""
    from aiguide.system_design import in_time
    late = math.exp(-1 / window)
    x = 6 / window
    return {"late": late, "x": x, "wait": (1 - math.exp(-x)) / x, "six_hourly": in_time(6, 1, window),
            "nightly": in_time(24, 2, window), "streaming": in_time(0, 1, window)}


def ml_system_design_c3(mu=40.0, lams=(20.0, 36.0), slo=0.2) -> dict:
    """M/M/1: mean and p95 response time (ms) at each arrival rate, and the largest rate meeting the p95 SLO."""
    from aiguide.system_design import p95
    out = {}
    for lam in lams:
        out[lam] = {"mean_ms": 1e3 / (mu - lam), "p95_ms": 1e3 * math.log(20) / (mu - lam),
                    "p95_chapter_ms": 1e3 * p95(1, lam, mu)}
    out["rate_gap"] = math.log(20) / slo
    out["lam_max"] = mu - math.log(20) / slo
    out["p95_at_max_ms"] = 1e3 * p95(1, out["lam_max"], mu)
    return out


# ---------------------------------------------- MLOps
def mlops_c1() -> dict:
    """Score of each section: automated tests count 1, manual tests with recorded results count 0.5."""
    parts = {"data": 5 * 1.0, "model": 4 * 0.5, "infra": 3 * 1.0, "monitoring": 0.0}
    return {"parts": parts, "total": sum(parts.values()), "score": min(parts.values())}


def mlops_c2(times=(10, 40, 40, 10), q=0.15) -> dict:
    from aiguide.mlops import expected_time
    reach = [(1 - q) ** i for i in range(len(times))]
    return {"step": expected_time(list(times), q, True), "restart": expected_time(list(times), q, False),
            "sum": sum(times), "weighted": sum(t * r for t, r in zip(times, reach)), "all_pass": (1 - q) ** len(times)}


def mlops_c3() -> dict:
    """Split the feature step of the chapter's pipeline into two parallel 15-minute steps; serial time, critical path,
    and the steps rerun when only new data arrives."""
    from aiguide.mlops import DEPS, STEPS, TIME, critical_path, plan_run
    steps = ["extract", "validate", "features_a", "features_b", "train", "baseline", "evaluate", "slices",
             "calibration", "register"]
    deps = {k: list(v) for k, v in DEPS.items() if k != "features"}
    deps["features_a"] = ["validate"]
    deps["features_b"] = ["validate"]
    deps["train"] = ["features_a", "features_b"]
    deps["baseline"] = ["features_a", "features_b"]
    time = {k: v for k, v in TIME.items() if k != "features"}
    time["features_a"] = time["features_b"] = 15
    rerun = plan_run(steps, deps, {"extract"})
    return {"serial": sum(time.values()), "critical": critical_path(steps, deps, time),
            "old_critical": critical_path(STEPS, DEPS, TIME), "rerun": rerun, "n_steps": len(steps)}


# ---------------------------------------------- deployment and serving
def deployment_serving_c1(replicas=6, service_ms=40.0, base=100.0, burst=250.0, seconds=30.0) -> dict:
    """Fluid model of a burst: capacity, backlog at the end of the burst, longest wait, time to clear."""
    cap = replicas * 1000 / service_ms
    backlog = (burst - cap) * seconds
    return {"capacity": cap, "backlog": backlog, "wait": backlog / cap, "clear": backlog / (cap - base)}


def deployment_serving_c2(p0=0.005, p1=0.01, share=0.05, rate=200.0) -> dict:
    from aiguide.serving import per_arm
    n = per_arm(p0, p1)
    return {"n": n, "canary_rate": share * rate, "seconds": n / (share * rate), "minutes": n / (share * rate) / 60}


def deployment_serving_c3(slo=0.9995, days=28, spent=0.05, hours=6) -> dict:
    minutes = (1 - slo) * days * 24 * 60
    return {"minutes": minutes, "burn": spent * days * 24 / hours, "spent_minutes": spent * minutes}


# ---------------------------------------------- monitoring
def psi_shares(e, a):
    """PSI of bin shares a against reference shares e (equation of the chapter, no flooring needed)."""
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a))


def monitoring_c1(n=200) -> dict:
    e = (0.25, 0.25, 0.25, 0.25)
    a = (0.10, 0.20, 0.30, 0.40)
    terms = [(ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a)]
    null = (len(e) - 1) * (1 / n + 1 / n)
    from scipy.stats import chi2
    q95 = float(chi2.ppf(0.95, len(e) - 1))
    return {"terms": terms, "psi": psi_shares(e, a), "null": null, "ratio": psi_shares(e, a) / null,
            "chi2_stat": psi_shares(e, a) / (2 / n), "chi2_95": q95, "psi_95": q95 * (2 / n)}


def monitoring_c2(slo=0.995, bad=2400, total=100_000, hours=6, days=30) -> dict:
    from aiguide.monitoring import burn_rate
    b = burn_rate(bad, total, slo)
    return {"error_rate": bad / total, "burn": b, "spent": b * hours / (days * 24)}


def monitoring_c3(observed=0.60, rate_good=0.02, rate_bad=0.10) -> dict:
    """Invert the selection: q r_g / (q r_g + (1 - q) r_b) = observed, solved for the share q of good answers."""
    from aiguide.monitoring import feedback_bias
    q = observed * rate_bad / (rate_good * (1 - observed) + observed * rate_bad)
    return {"quality": q, "check": feedback_bias(q, rate_good, rate_bad)["observed"],
            "coef": rate_good - observed * rate_good + observed * rate_bad, "rhs": observed * rate_bad}


# ---------------------------------------------- GenAI evaluation
def genai_evaluation_c1(mean=0.75, var_p=0.04) -> dict:
    from aiguide.genai_eval import accuracy_se
    within = mean * (1 - mean) - var_p
    cfg = {"300x1": (300, 1), "300x3": (300, 3), "900x1": (900, 1)}
    return {"within": within, **{k: accuracy_se(var_p, mean, n, r) for k, (n, r) in cfg.items()}}


def genai_evaluation_c2(table=((120, 25), (15, 40))) -> dict:
    from aiguide.genai_eval import cohen_kappa
    n = sum(map(sum, table))
    p_o = (table[0][0] + table[1][1]) / n
    r1 = sum(table[0]) / n
    r2 = (table[0][0] + table[1][0]) / n
    p_e = r1 * r2 + (1 - r1) * (1 - r2)
    return {"p_o": p_o, "r1": r1, "r2": r2, "p_e": p_e, "kappa": (p_o - p_e) / (1 - p_e),
            "kappa_chapter": float(cohen_kappa(table))}


def genai_evaluation_c3(p_obs=0.6, sens=0.85, spec=0.9) -> dict:
    from aiguide.genai_eval import corrected_rate
    weak = 0.55
    return {"corrected": corrected_rate(p_obs, sens, spec), "num": p_obs + spec - 1, "den": sens + spec - 1,
            "gain": 1 / (sens + spec - 1), "weak_gain": 1 / (2 * weak - 1),
            "weak_at": corrected_rate(0.5, weak, weak), "weak_plus": corrected_rate(0.52, weak, weak),
            "weak_minus": corrected_rate(0.48, weak, weak)}


# ---------------------------------------------- model optimization
def model_optimization_c1(w=(0.6, -0.2, 0.05, -0.9)) -> dict:
    """Symmetric per-tensor quantization with the chapter's `quantize`, at 8 and 4 bits."""
    import torch
    from aiguide.model_opt import quantize
    x = torch.tensor(w, dtype=torch.float64)
    out = {}
    for bits in (8, 4):
        q, s = quantize(x, bits)
        hat = q * s
        err = (hat - x).abs()
        out[bits] = {"scale": float(s), "ratio": (x / s).tolist(), "q": [int(v) for v in q.tolist()],
                     "hat": hat.tolist(), "err": err.tolist(), "max_err": float(err.max()), "half": float(s) / 2}
    return out


def model_optimization_c2(n_params=13e9, group=64, kv_gb=30.0, memory_gb=80.0) -> dict:
    from aiguide.model_opt import decode_ms, weight_bytes
    out = {}
    for name, bits, g in (("float16", 16, None), ("int8", 8, group), ("int4", 4, group)):
        b = weight_bytes(n_params, bits, g)
        out[name] = {"bytes_per": b / n_params, "gb": b / 1e9, "ms": decode_ms(n_params, b / n_params),
                     "fits": b / 1e9 + kv_gb <= memory_gb, "spare_gb": memory_gb - kv_gb - b / 1e9}
    return out


def softmax(z, T=1.0):
    m = max(z)
    e = [math.exp((v - m) / T) for v in z]
    s = sum(e)
    return [v / s for v in e]


def model_optimization_c3(z=(3.0, 0.0, 0.0)) -> dict:
    p1, p4 = softmax(z, 1.0), softmax(z, 4.0)
    ent = lambda p: -sum(v * math.log(v) for v in p)       # noqa: E731
    return {"t1": p1, "t4": p4, "den1": math.exp(3) + 2, "den4": math.exp(0.75) + 2,
            "h1": ent(p1), "h4": ent(p4), "h_max": math.log(3)}


# ============================================================== [N] exercises (proofs: numerical checks of the claims)
# ---------------------------------------------- problem framing
def problem_framing_n2() -> dict:
    """Index c/(1 - p) of each stage of the chapter's example, and the gated value of every order of the three stages."""
    import itertools
    from aiguide.framing import PAYOFF, STAGES, staged_value
    return {"index": [c / (1 - p) for c, p in STAGES],
            "orders": {perm: staged_value([STAGES[i] for i in perm], PAYOFF) for perm in itertools.permutations(range(3))}}


def problem_framing_n3(b=0.78, n_gap=604) -> dict:
    """Factor 2^(1/b) by which the sample size grows when the gap to the ceiling halves."""
    f = 2 ** (1 / b)
    return {"exponent": 1 / b, "factor": f, "n_half": n_gap * f}


# ---------------------------------------------- data engineering
def data_engineering_n1(triple=(0.95, 0.80, 0.60)) -> dict:
    """Majority accuracy of the chapter's triple, and the odds criterion o1 > o2 o3 for majority < best."""
    odds = [p / (1 - p) for p in triple]
    return {"majority": majority3(*triple), "o1": odds[0], "o23": odds[1] * odds[2]}


def data_engineering_n2(n=100_000, d=30, c=0.001, k=100) -> dict:
    p = 1 - (1 - c) ** k
    return {"p_chunk": p, "expected": n + (d - 1) * n * p}


def data_engineering_n3(m=1e12, bits=256) -> dict:
    return {"pairs_bound": m * (m - 1) / 2 / 2 ** bits, "bound": m * m / 2 ** (bits + 1), "two257": 2.0 ** (bits + 1)}


# ---------------------------------------------- ML system design
def ml_system_design_n1(window=48.0, cases=((6, 1), (24, 2))) -> dict:
    """Exact in-time share against the approximation exp(-(T/2 + L)/w); their ratio and 1 + (T/w)^2/24."""
    from aiguide.system_design import in_time
    out = {}
    for T, L in cases:
        exact, approx = in_time(T, L, window), math.exp(-(T / 2 + L) / window)
        out[(T, L)] = {"exact": exact, "approx": approx, "ratio": exact / approx, "series": 1 + (T / window) ** 2 / 24}
    return out


def ml_system_design_n2(r=20.0, mu=40.0, ts=(0.02, 0.05, 0.1), n=400_000, seed=0) -> dict:
    """Monte Carlo tail of X + S (X ~ Exp(r), S ~ Exp(mu)) against the closed form; and the c = 1 case of the
    chapter's response_tail against exp(-(mu - lam) t)."""
    import numpy as np
    from aiguide.system_design import response_tail
    rng = np.random.default_rng(seed)
    tot = rng.exponential(1 / r, n) + rng.exponential(1 / mu, n)
    rows = [(t, float((tot > t).mean()), (r * math.exp(-mu * t) - mu * math.exp(-r * t)) / (r - mu)) for t in ts]
    c1 = [(response_tail(t, 1, 20.0, 40.0), math.exp(-20.0 * t)) for t in ts]
    return {"rows": rows, "c1": c1}


# ---------------------------------------------- MLOps
def mlops_n1(trials=2000, seed=0) -> dict:
    """Random pipelines: E_restart >= E_step always, with equality for n = 1 or q = 0."""
    import random
    from aiguide.mlops import expected_time
    rng = random.Random(seed)
    worst = math.inf
    for _ in range(trials):
        n = rng.randint(1, 8)
        t = [rng.uniform(1, 60) for _ in range(n)]
        q = rng.choice([0.0, rng.uniform(0, 0.5)])
        step, restart = expected_time(t, q, True), expected_time(t, q, False)
        worst = min(worst, restart - step)
        if n == 1 or q == 0:
            assert abs(restart - step) < 1e-9
        else:
            assert restart > step
    return {"min_gap": worst}


def mlops_n2(ks=(2, 5, 10, 20, 50), auc=0.70, n_val=500, churn=0.185) -> dict:
    """Exact E[max of k standard normals] against sqrt(2 ln k); Hanley-McNeil standard error of an AUC of 0.70 on
    500 validation customers, and the inflation the independent model would predict at k = 50."""
    from aiguide.genai_eval import expected_max_normal
    rows = [(k, expected_max_normal(k), math.sqrt(2 * math.log(k))) for k in ks]
    n1 = round(churn * n_val)
    n0 = n_val - n1
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))
    return {"rows": rows, "n1": n1, "se": se, "iid_inflation_50": se * rows[-1][1]}


def mlops_n3(n=20_000, base=-1.5, seed=0) -> dict:
    """Well-specified logistic data: AUC is invariant under a strictly increasing map of the scores, and balanced
    class weights move the intercept by about ln(n0/n1) while leaving the slopes and the AUC almost unchanged."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (rng.random(n) < 1 / (1 + np.exp(-(base + X @ np.array([1.0, -0.5, 0.25]))))).astype(int)
    plain = LogisticRegression(C=1e6, max_iter=1000).fit(X, y)
    bal = LogisticRegression(C=1e6, max_iter=1000, class_weight="balanced").fit(X, y)
    s, sb = plain.predict_proba(X)[:, 1], bal.predict_proba(X)[:, 1]
    n1 = y.sum()
    return {"auc": roc_auc_score(y, s), "auc_bal": roc_auc_score(y, sb), "auc_cubed": roc_auc_score(y, np.exp(5 * s) ** 3),
            "shift": float(bal.intercept_[0] - plain.intercept_[0]), "log_ratio": math.log((n - n1) / n1),
            "slope_gap": float(np.abs(bal.coef_ - plain.coef_).max()), "mean_bal": float(sb.mean()), "rate": y.mean(),
            "chapter_odds": 0.818 / 0.182, "chapter_shift": math.log(0.818 / 0.182)}


# ---------------------------------------------- deployment and serving
def deployment_serving_n1(a=0.008, beta=0.001, loads=(100, 300, 600)) -> dict:
    """Fixed point a lam / (1 - beta lam) of dynamic batching and the smallest stable batch, per load."""
    out = {}
    for lam in loads:
        fixed = a * lam / (1 - beta * lam)
        out[lam] = {"fixed": fixed, "smallest": math.floor(fixed + 1e-9) + 1}   # strictly above the fixed point
    return out


def deployment_serving_n2(shares=(0.01, 0.05, 0.20), rate=100.0, p=0.01, n=2530, sims=4000, z=1.645, seed=0) -> dict:
    """A GOOD version (same error rate p in both arms) under a canary with share f, tested every minute with the
    fixed-sample one-sided z-test until the canary arm has n requests. Share of releases wrongly rolled back."""
    import numpy as np
    out = {}
    for f in shares:
        rng = np.random.default_rng(seed)
        per_c, per_k = round(f * rate * 60), round((1 - f) * rate * 60)
        looks = math.ceil(n / per_c)
        cc, kc, nc, nk = np.zeros(sims), np.zeros(sims), 0, 0
        rej = np.zeros(sims, bool)
        for _ in range(looks):
            mc = min(per_c, n - nc)
            mk = round(per_k * mc / per_c)
            cc += rng.binomial(mc, p, sims)
            kc += rng.binomial(mk, p, sims)
            nc, nk = nc + mc, nk + mk
            pb = (cc + kc) / (nc + nk)
            se = np.sqrt(pb * (1 - pb) * (1 / nc + 1 / nk))
            zz = np.divide(cc / nc - kc / nk, se, out=np.zeros(sims), where=se > 0)
            rej |= zz > z
        out[f] = {"looks": looks, "false_rollback": float(rej.mean())}
    return out


def deployment_serving_n3(stall=1.0, period=10.0, service=0.010, lam=50.0, send_every=0.020) -> dict:
    """p99 with negligible service, (S - t)/T = 0.01; p99 when the backlog is served at `service` seconds per
    request, (S + s - t)/((1 - lam s) T) = 0.01; share of slow requests seen by a one-connection closed loop."""
    return {"ideal": stall - 0.01 * period, "refined": stall + service - 0.01 * (1 - lam * service) * period,
            "closed_share": send_every / period, "closed_requests": period / send_every}


# ---------------------------------------------- monitoring
def monitoring_n1(B=10, n_ref=5000, n_cur=1000, reps=2000, seed=0) -> dict:
    """PSI between two multinomial samples of the same distribution (equal bins): mean against
    (B - 1)(1/n_ref + 1/n_cur), and the share above the chi-square 95% quantile."""
    import numpy as np
    from scipy import stats
    rng = np.random.default_rng(seed)
    p = np.full(B, 1 / B)
    e = rng.multinomial(n_ref, p, reps) / n_ref
    a = rng.multinomial(n_cur, p, reps) / n_cur
    e, a = np.clip(e, 1e-12, None), np.clip(a, 1e-12, None)
    psi = ((a - e) * np.log(a / e)).sum(1)
    scale = 1 / n_ref + 1 / n_cur
    return {"mean": float(psi.mean()), "formula": (B - 1) * scale,
            "above95": float((psi / scale > stats.chi2.ppf(0.95, B - 1)).mean()), "chi2_95": stats.chi2.ppf(0.95, B - 1)}


def monitoring_n2(delta=0.06, p=0.2, z_star=4.0, power=0.9) -> dict:
    """Smallest monthly slice size m detecting a calibration error delta at the first check with probability `power`
    (normal approximation, variance under the alternative), the simpler version with unit variance, and the exact
    binomial detection probability at both sizes."""
    from scipy import stats
    zq = stats.norm.ppf(power)
    tau = math.sqrt((p + delta) * (1 - p - delta) / (p * (1 - p)))

    def m_for(t):
        return ((z_star + zq * t) * math.sqrt(p * (1 - p)) / delta) ** 2

    def normal_power(m, k=1):
        mu = delta * math.sqrt(k * m / (p * (1 - p)))
        return stats.norm.cdf((mu - z_star) / tau) + stats.norm.cdf((-mu - z_star) / tau)

    def exact(m):
        sd = math.sqrt(m * p * (1 - p))
        hi, lo = m * p + z_star * sd, m * p - z_star * sd
        return stats.binom.sf(math.floor(hi), m, p + delta) + stats.binom.cdf(math.ceil(lo) - 1, m, p + delta)

    m1, m0 = math.ceil(m_for(tau)), math.ceil(m_for(1.0))
    return {"zq": zq, "tau": tau, "tau2": tau * tau, "m_raw": m_for(tau), "m": m1, "m_simple": m0,
            "power_m": normal_power(m1), "power_m_minus": normal_power(m1 - 1), "exact_m": exact(m1),
            "exact_simple": exact(m0), "mu_m": delta * math.sqrt(m1 / (p * (1 - p)))}


# ---------------------------------------------- GenAI evaluation
def genai_evaluation_n1(pi=0.735, sens=0.95, spec=0.60, n_eval=1000, n_cal=200) -> dict:
    """Delta-method variance of the corrected rate for the experiment of the judge table, and the coverage that
    the evaluation-only interval would then have."""
    from scipy import stats
    p = sens * pi + (1 - spec) * (1 - pi)
    D = sens + spec - 1
    t1 = p * (1 - p) / n_eval
    t2 = pi * sens * (1 - sens) / n_cal
    t3 = (1 - pi) * spec * (1 - spec) / n_cal
    total, eval_only = math.sqrt(t1 + t2 + t3) / D, math.sqrt(t1) / D
    return {"p": p, "D": D, "t1": t1, "t2": t2, "t3": t3, "se_total": total, "se_eval": eval_only,
            "coverage": 2 * stats.norm.cdf(1.96 * eval_only / total) - 1}


def genai_evaluation_n2(q=0.3, t=0.5, seeds=range(20)) -> dict:
    """Mean conflict share of the chapter's position_bias over seeds (expected value exactly q), and the conflict
    probability if the true preference were redrawn independently for every verdict (then it is not q)."""
    from aiguide.genai_eval import position_bias
    rs = [position_bias(t, q, n=20_000, seed=s) for s in seeds]
    u = (1 - q) * t
    return {"conflict": sum(r["disagree"] for r in rs) / len(rs),
            "corrected": sum(r["corrected"] for r in rs) / len(rs),
            "redrawn": (q + u) * (1 - u) + (1 - q - u) * u}


# ---------------------------------------------- model optimization
def model_optimization_n1(ratios=(1.0, 2.0, 4.0, 8.0)) -> dict:
    """Mean squared rounding error of w ~ N(0, 1) on the grid s Z (no clipping), divided by s^2/12."""
    from scipy import integrate, stats
    out = {}
    for s in ratios:
        tot = 0.0
        for k in range(-60, 61):
            lo, hi = max((k - 0.5) * s, -12.0), min((k + 0.5) * s, 12.0)
            if lo < hi:
                tot += integrate.quad(lambda w, k=k: (w - k * s) ** 2 * stats.norm.pdf(w), lo, hi, limit=200)[0]
        out[s] = {"mse": tot, "ratio": tot / (s * s / 12)}
    return out


def model_optimization_n2(zt=(2.0, 1.0, -1.0), zs=(1.0, 1.0, 0.0), temps=(1.0, 2.0, 10.0)) -> dict:
    """T^2 times the gradient of KL(softmax(zt/T) || softmax(zs/T)) w.r.t. zs, by autograd and by (p_s - p_t)/T,
    against the large-T limit ((zs - mean) - (zt - mean))/K."""
    import torch
    out = {}
    for T in temps:
        z = torch.tensor(zs, dtype=torch.float64, requires_grad=True)
        pt = torch.softmax(torch.tensor(zt, dtype=torch.float64) / T, 0)
        kl = (pt * (pt.log() - torch.log_softmax(z / T, 0))).sum()
        kl.backward()
        closed = (torch.softmax(z.detach() / T, 0) - pt) / T
        out[T] = {"autograd": (T * T * z.grad).tolist(), "closed": (T * T * closed).tolist()}
    K = len(zs)
    ms, mt = sum(zs) / K, sum(zt) / K
    out["limit"] = [((a - ms) - (b - mt)) / K for a, b in zip(zs, zt)]
    return out


def model_optimization_n3(p=(0.6, 0.3, 0.1), z=(0.5, 0.0, -0.5), draws=200_000, seed=0) -> dict:
    """Mean over y ~ p of the hard-label gradient softmax(z) - e_y, against the soft-target gradient softmax(z) - p;
    per-position label noise 1 - sum p^2; and the token count of the hard-label row, 2000 steps x 8 x 64."""
    import numpy as np
    rng = np.random.default_rng(seed)
    q = np.exp(z) / np.exp(z).sum()
    y = rng.choice(len(p), draws, p=p)
    hard = (q[None, :] - np.eye(len(p))[y]).mean(0)
    return {"hard": hard.tolist(), "soft": (q - np.array(p)).tolist(), "noise": 1 - sum(v * v for v in p),
            "tokens": 2000 * 8 * 64}
