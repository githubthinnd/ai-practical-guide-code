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


# ============================================== [A] exercises (applied): reference solutions
# ---------------------------------------------- problem framing
def problem_framing_a1(seed=0) -> dict:
    """The report's policy on P01: the chapter's logistic model (test AUC), contacting customers above 0.5 against
    contacting those above the break-even p*: share contacted, precision (mean true probability), expected profit
    (dollars, true probabilities) and the expected fall of the churn rate over all test customers (save rate
    times the summed true probabilities of those contacted, divided by the number of customers)."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from aiguide import framing as F
    X, y, p = F.p01_arrays()
    tr, te = F.split(len(y), seed)
    q = F.fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pt = p[te]
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    out = {"auc": float(roc_auc_score(y[te], q)), "break_even": be, "base_rate": float(pt.mean())}
    for name, c in (("half", q > 0.5), ("p_star", q > be)):
        out[name] = {"share": float(c.mean()), "count": int(c.sum()), "precision": float(pt[c].mean()),
                     "profit": F.expected_profit(pt, c, F.VALUE, F.COST, F.SAVE),
                     "churn_drop": float(F.SAVE * pt[c].sum() / len(pt))}
    return out


def problem_framing_a2(saves=(0.1, 0.3, 0.5), costs=(100.0, 300.0), seed=0) -> dict:
    """The chapter's policy table recomputed for several save rates s (the break-even moves to c / (s V)): expected
    profit and share contacted of every policy, and the most profitable policy."""
    import numpy as np
    from aiguide import framing as F
    X, y, p = F.p01_arrays()
    tr, te = F.split(len(y), seed)
    q = F.fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pt = p[te]
    out = {}
    for s in saves:
        for c in costs:
            be = F.break_even(F.VALUE, c, s)
            pol = {"nothing": np.zeros(len(te), bool), "everyone": np.ones(len(te), bool), "rule": X[te][:, 2] >= 3,
                   "model": q > be, "oracle": pt > be}
            row = {k: {"profit": F.expected_profit(pt, v, F.VALUE, c, s), "share": float(v.mean())} for k, v in pol.items()}
            best = max((k for k in row if k != "oracle"), key=lambda k: row[k]["profit"])
            out[(s, c)] = {"break_even": be, "rows": row, "best": best}
    return out


def problem_framing_a3(grids=((2, 2), (5, 5)), seed=0) -> dict:
    """Estimating the AUC ceiling from observed data only. Exact duplicates: customers sharing all five discrete
    features (tenure, calls, login, plan, highlands) on the 1500 test customers, and the in-sample AUC of their group
    churn rates. Coarsened groups: tenure and login cut into quantile bins (fitted on the training customers), calls
    capped at 3, plan, highlands. Upper estimate: AUC on the test customers of the test group churn rates (in-sample,
    optimistic). Lower estimate: AUC on the test customers of the training group churn rates (cross-fitted). The true
    ceiling is the AUC of the generator's probabilities on the same test customers."""
    import collections
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from aiguide import framing as F
    X, y, p = F.p01_arrays()
    tr, te = F.split(len(y), seed)
    keys = [tuple(r) for r in X[te][:, 1:6]]
    g = collections.defaultdict(list)
    for k, v in zip(keys, y[te]):
        g[k].append(v)
    exact = {"groups": len(g), "singletons": int(sum(len(g[k]) == 1 for k in keys)),
             "auc": float(roc_auc_score(y[te], [np.mean(g[k]) for k in keys]))}
    out = {"ceiling": float(roc_auc_score(y[te], p[te])), "exact": exact}
    for nt, nl in grids:
        t = np.digitize(X[:, 1], np.quantile(X[tr][:, 1], np.linspace(0, 1, nt + 1)[1:-1]))
        lg = np.digitize(X[:, 3], np.quantile(X[tr][:, 3], np.linspace(0, 1, nl + 1)[1:-1]))
        K = list(zip(t, lg, np.minimum(X[:, 2], 3), X[:, 4], X[:, 5]))
        gt, gtr = collections.defaultdict(list), collections.defaultdict(list)
        for i in te:
            gt[K[i]].append(y[i])
        for i in tr:
            gtr[K[i]].append(y[i])
        prior = float(y[tr].mean())
        upper = roc_auc_score(y[te], [np.mean(gt[K[i]]) for i in te])
        lower = roc_auc_score(y[te], [np.mean(gtr[K[i]]) if K[i] in gtr else prior for i in te])
        out[(nt, nl)] = {"groups": len(set(K)), "upper": float(upper), "lower": float(lower)}
    return out


# ---------------------------------------------- data engineering
def data_engineering_a1(seed=0) -> dict:
    """The chapter's point-in-time experiment read as the diagnosis: AUC of the feature and of the model offline and
    online, the calibration gap, and the mean of 'calls in the last 30 days' among churners and non-churners as
    extracted (day 330) and as of the label date (day 300); the share of churners with a call after the label date."""
    import numpy as np
    from aiguide import dataeng as D
    r = D.point_in_time_experiment(seed)
    calls, y = D.call_events(seed=seed)
    cnt = lambda ts, a, b: sum(a < t <= b for t in ts)
    naive = np.array([cnt(c, 300, 330) for c in calls])
    pit = np.array([cnt(c, 270, 300) for c in calls])
    after = np.array([any(t > 300 for t in c) for c in calls])
    r.update({"naive_churn": float(naive[y == 1].mean()), "naive_stay": float(naive[y == 0].mean()),
              "pit_churn": float(pit[y == 1].mean()), "pit_stay": float(pit[y == 0].mean()),
              "after_churn": float(after[y == 1].mean()), "after_stay": float(after[y == 0].mean())})
    return r


P02_CONTRACT = {
    "columns": ["date", "store", "item", "sales", "promo", "holiday"],
    "range": {"sales": (0, 1000)},
    "max_null": {"sales": 0.01},
    "allowed": {"store": {0, 1, 2, 3}, "item": set(range(8)), "promo": {True, False}, "holiday": {True, False}},
}


def p02_rows(last_days=28):
    """The last `last_days` days of the 32 P02 series as dict rows (date as a numpy datetime64 day)."""
    from aiguide.datasets import p02_demand
    d = p02_demand()
    S, T = d["sales"].shape
    start = __import__("numpy").datetime64(d.get("start", "2023-01-01"))
    rows = []
    for t in range(T - last_days, T):
        for s in range(S):
            rows.append({"date": start + t, "store": int(d["store"][s]), "item": int(d["item"][s]),
                         "sales": int(d["sales"][s, t]), "promo": bool(d["promo"][s, t]), "holiday": bool(d["holiday"][t])})
    return rows


def check_p02_contract(rows, today, contract=P02_CONTRACT, stale_days=1, zero_run=3, busy=5.0):
    """The chapter's `check_contract` (schema, range, nulls, allowed values) plus three clauses it does not cover:
    uniqueness of the key (date, store, item); freshness (the newest date is at least today - stale_days); stock-out
    (a series whose median sales over the batch is at least `busy` units has `zero_run` or more consecutive zero days)."""
    import collections
    import numpy as np
    from aiguide.dataeng import check_contract
    bad = check_contract(rows, contract)
    if "schema" in bad:
        return bad
    keys = [(r["date"], r["store"], r["item"]) for r in rows]
    if len(set(keys)) < len(keys):
        bad.append("unique:date,store,item")
    if max(r["date"] for r in rows) < today - np.timedelta64(stale_days, "D"):
        bad.append("freshness")
    series = collections.defaultdict(dict)
    for r in rows:
        series[(r["store"], r["item"])][r["date"]] = r["sales"]
    for k, by_day in series.items():
        vals = [by_day[d] if by_day[d] is not None else -1 for d in sorted(by_day)]
        if np.median([v for v in vals if v >= 0]) < busy:
            continue
        run = longest = 0
        for v in vals:
            run = run + 1 if v == 0 else 0
            longest = max(longest, run)
        if longest >= zero_run:
            bad.append(f"stockout:{k[0]}-{k[1]}")
    return bad


def data_engineering_a2(seed=0) -> dict:
    """Seven defects planted in the last 28 days of P02 (896 rows), each in its own copy, and the clauses violated.
    Also the slow item's zero days in the clean batch (which the stock-out clause must not flag)."""
    import copy
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = p02_rows()
    today = max(r["date"] for r in rows) + np.timedelta64(1, "D")
    batches = {"clean": copy.deepcopy(rows)}
    b = copy.deepcopy(rows)
    for r in b:
        r["sales"] = r["sales"] * 12                       # the source switched from cartons of 12 to single units
    batches["unit_change"] = b
    b = copy.deepcopy(rows)
    for i in rng.choice(len(b), 90, replace=False):
        b[i]["sales"] = None
    batches["null_spike"] = b
    b = copy.deepcopy(rows)
    batches["duplicates"] = b + copy.deepcopy(b[-32:])     # the last day sent twice
    b = copy.deepcopy(rows)
    first = min(r["date"] for r in b)
    for r in b:
        if r["store"] == 0 and r["date"] == first:
            r["store"] = 4                                  # a new store not in the contract
    batches["new_store"] = b
    b = copy.deepcopy(rows)
    for r in b:
        r["units"] = r.pop("sales")
    batches["renamed_column"] = b
    batches["stale"] = [r for r in copy.deepcopy(rows) if r["date"] < today - np.timedelta64(3, "D")]
    b = copy.deepcopy(rows)
    target = (0, 0)
    days = sorted({r["date"] for r in b})[-10:-3]          # seven days in a row
    for r in b:
        if (r["store"], r["item"]) == target and r["date"] in days:
            r["sales"] = 0
    batches["stockout"] = b
    slow = [r["sales"] for r in rows if r["item"] == 7]
    out = {k: check_p02_contract(v, today) for k, v in batches.items()}
    out["slow_zero_share"] = float(np.mean([s == 0 for s in slow]))
    out["max_sales"] = max(r["sales"] for r in rows)
    out["target_median"] = float(np.median([r["sales"] for r in rows if (r["store"], r["item"]) == target]))
    out["rows"] = len(rows)
    return out


def data_engineering_a3(sigmas=(0.01, 0.1, 0.3, 1.0), grid=None, seed=0) -> dict:
    """The chapter's synthetic-data experiment with the copying generator's noise set to sigma standard deviations
    (standardized units): TSTR AUC and median DCR for each sigma, the holdout DCR (the 0.221 mark), and the smallest
    sigma on a fine grid whose median DCR exceeds the mark; `linked` is the share of synthetic rows whose nearest real
    training row is the row they were copied from (a re-identification proxy). The random draws repeat the chapter's
    sequence (Gaussian generator first), and the same standard-normal noise is scaled by each sigma."""
    import math
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from aiguide.datasets import PLANS, p01_churn
    rows = p01_churn()
    X = np.array([[math.log(r["monthly_spend"]), r["tenure_months"], r["support_calls_90d"],
                   r["days_since_login"] if r["days_since_login"] is not None else 30, PLANS.index(r["plan"])]
                  for r in rows])
    y = np.array([r["churn"] for r in rows])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, te = idx[:2500], idx[2500:]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    for c in (0, 1):
        Xc = X[tr][y[tr] == c]
        rng.multivariate_normal(Xc.mean(0), np.cov(Xc.T), len(Xc))
    z = rng.standard_normal(X[tr].shape)
    nn = NearestNeighbors(n_neighbors=1).fit((X[tr] - mu) / sd)
    dcr = lambda Z: float(np.median(nn.kneighbors((Z - mu) / sd)[0]))

    def one(s):
        Xs = X[tr] + s * sd * z
        m = LogisticRegression(max_iter=2000).fit((Xs - mu) / sd, y[tr])
        linked = float(np.mean(nn.kneighbors((Xs - mu) / sd)[1][:, 0] == np.arange(len(tr))))
        return {"auc": float(roc_auc_score(y[te], m.predict_proba((X[te] - mu) / sd)[:, 1])), "dcr": dcr(Xs),
                "linked": linked}
    out = {"holdout_dcr": dcr(X[te]), "rows": {s: one(s) for s in sigmas}}
    grid = grid or [round(0.01 * k, 2) for k in range(5, 21)]
    out["first_above"] = next(s for s in grid if one(s)["dcr"] > out["holdout_dcr"])
    return out


# ---------------------------------------------- ML system design
def ml_system_design_a1(holdouts=(0.05, 0.1, 0.2), seeds=50) -> dict:
    """The chapter's campaign experiment for several holdout shares: mean and standard deviation of the holdout
    estimate over `seeds` seeds (true effect 0.3), and for seed 0 the holdout size, the expected profit forgone by
    not contacting the holdout (opportunity cost) and its share of the full campaign's expected profit."""
    from aiguide.system_design import feedback_experiment, feedback_seeds
    out = {}
    for h in holdouts:
        s = feedback_seeds(seeds, h)
        r = feedback_experiment(0, h)
        out[h] = {"mean": s["mean"], "sd": s["sd"], "coverage": s["coverage"], "naive_mean": s["naive_mean"],
                  "holdout_n": r["holdout_n"], "cost": r["holdout_cost"],
                  "cost_share": r["holdout_cost"] / r["profit_before"], "naive": r["naive"],
                  "rate_contacted": r["rate_contacted"], "rate_not": r["rate_not"]}
    return out


def ml_system_design_a2(loss=20.0, seps=(2.0, 1.0), taus=None) -> dict:
    """Total expected cost per query (calls plus `loss` per wrong answer) of the chapter's router, minimised over a
    grid of thresholds tau, for each separation; against sending everything to the small or to the large model
    (no router fee)."""
    from aiguide.system_design import ACC, COSTS, HARD, router
    taus = taus or [round(-3 + 0.01 * k, 2) for k in range(1101)]
    small = sum(s * ACC["small"][k] for k, s in (("easy", 1 - HARD), ("hard", HARD)))
    large = sum(s * ACC["large"][k] for k, s in (("easy", 1 - HARD), ("hard", HARD)))
    out = {"small": COSTS[1] + (1 - small) * loss, "large": COSTS[2] + (1 - large) * loss,
           "small_acc": small, "large_acc": large,
           "hard_small": COSTS[1] + (1 - ACC["small"]["hard"]) * loss, "hard_large": COSTS[2] + (1 - ACC["large"]["hard"]) * loss,
           "hard_breakeven": (COSTS[2] - COSTS[1]) / (ACC["large"]["hard"] - ACC["small"]["hard"])}
    for sep in seps:
        best = None
        for t in taus:
            acc, cost, big = router(t, sep, HARD, ACC, COSTS)
            total = cost + (1 - acc) * loss
            if best is None or total < best["total"]:
                best = {"tau": t, "total": total, "acc": acc, "call_cost": cost, "large": big}
        best["saving"] = min(out["small"], out["large"]) - best["total"]
        out[sep] = best
    return out


def simulate_queue_lognormal(c, lam=100.0, mean=0.05, cv=0.3, n=200_000, seed=0):
    """The chapter's `simulate_queue` (same arrival draws, same first-come first-served dispatch) with log-normal
    service times of the given mean and coefficient of variation."""
    import heapq
    import math
    import numpy as np
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1 / lam, n))
    s2 = math.log(1 + cv * cv)
    work = rng.lognormal(math.log(mean) - s2 / 2, math.sqrt(s2), n)
    free = [0.0] * c
    out = np.empty(n)
    for i in range(n):
        start = max(arrive[i], heapq.heappop(free))
        heapq.heappush(free, start + work[i])
        out[i] = start + work[i] - arrive[i]
    return out


def ml_system_design_a3(lam=100.0, mean=0.05, cv=0.3, slo=0.120, replicas=(6, 7, 8, 9), warmup=10_000) -> dict:
    """Simulated p95 (ms) with log-normal service for several replica counts, the fewest replicas meeting the SLO;
    the M/M/c p95 (formula) for the same counts and for many replicas, and the exponential service time's own p95,
    the floor M/M/c can never go below; the log-normal service time's own p95."""
    import math
    from statistics import NormalDist
    from aiguide.system_design import p95
    import numpy as np
    sim = {c: float(np.quantile(simulate_queue_lognormal(c, lam, mean, cv)[warmup:], 0.95)) * 1000 for c in replicas}
    mmc = {c: p95(c, lam, 1 / mean) * 1000 for c in tuple(replicas) + (20, 50)}
    s2 = math.log(1 + cv * cv)
    service_p95 = mean * math.exp(-s2 / 2 + math.sqrt(s2) * NormalDist().inv_cdf(0.95)) * 1000
    return {"sim": sim, "fewest": min(c for c in replicas if sim[c] <= slo * 1000), "mmc": mmc,
            "exp_floor": math.log(20) * mean * 1000, "service_p95": service_p95}


# ---------------------------------------------- MLOps
def mlops_a1(seed=0, champion_seed=1, tol=0.02) -> dict:
    """Two tests for the dropped-region bug that need no extra highlands customers. The champion is the reference
    logistic model trained on another split (`champion_seed`); candidates are the reference and the region-dropping
    model trained on the seed-`seed` split; all are scored on the seed-`seed` test customers.
    (i) Directional test with the chapter's `directional`: adding 1 to the highlands flag must raise the score for 99%
    of customers. (ii) Paired slice-shift test: the mean score change candidate - champion on highlands customers minus
    the same change on the others must stay within `tol`."""
    import numpy as np
    from aiguide import framing as F
    from aiguide.mlops import _lr, directional
    X, y, p = F.p01_arrays()
    tr, te = F.split(len(y), seed)
    tr1, _ = F.split(len(y), champion_seed)
    champ = _lr().fit(X[tr1], y[tr1])
    ref = _lr().fit(X[tr], y[tr])
    region = _lr().fit(X[tr][:, :5], y[tr])
    preds = {"ref": lambda A: ref.predict_proba(A)[:, 1], "region": lambda A: region.predict_proba(A[:, :5])[:, 1]}
    base = champ.predict_proba(X[te])[:, 1]
    hl = X[te][:, 5] == 1
    out = {"highlands": int(hl.sum()), "tol": tol}
    for name, f in preds.items():
        d = f(X[te]) - base
        shift = float(d[hl].mean() - d[~hl].mean())
        out[name] = {"directional": directional(f, X[te], 5, 1.0),
                     "raised": float(np.mean(f(X[te] + np.eye(6)[5]) > f(X[te]))),
                     "shift": shift, "shift_pass": abs(shift) <= tol,
                     "sd_diff": float(d[hl].std(ddof=1)), "se_shift": float(d[hl].std(ddof=1) / np.sqrt(hl.sum()))}
    return out


def _drift_month(t, n=1000, seed=0, broken=(), speed=1.0):
    """`mlops.drift_month` with every drift rate multiplied by `speed` (speed 1 reproduces it draw for draw)."""
    import numpy as np
    from aiguide import framing as F
    X0 = F.p01_arrays()[0]
    rng = np.random.default_rng([seed, t + 100])
    X = X0[rng.integers(0, len(X0), n)].copy()
    X[:, 3] += 0.3 * speed * t
    z = (-1.2 + 0.025 * speed * t - 0.04 * X[:, 1] + (0.35 - 0.0125 * speed * t) * X[:, 2] - 0.5 * X[:, 4]
         + 0.03 * X[:, 3] + 0.4 * X[:, 5])
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    if t in broken:
        y = y * (rng.random(n) < 0.5)
    return X, y, p


def _ct_run(speed, seed, months=24, broken=(14,), window=3, delay=2, gate=0.05, trigger=0.03):
    """`mlops.ct_experiment` restricted to the two automatic policies (gated monthly, triggered), on `_drift_month`."""
    import numpy as np
    from aiguide import framing as F
    from aiguide.mlops import gate_passes
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    data = {t: _drift_month(t, seed=seed, broken=broken, speed=speed) for t in range(-window - delay - 1, months)}

    passed = gate_passes({t: float(d[1].mean()) for t, d in data.items()}, gate)

    def kept(last):
        return [t for t in range(last - window + 1, last + 1) if t in passed]
    out = {"oracle": sum(F.expected_profit(data[t][2], data[t][2] > be, F.VALUE, F.COST, F.SAVE) for t in range(months)),
           "gated_out": sum(t not in passed for t in range(-delay, months - delay))}
    for pol in ("gated", "triggered"):
        model, fits, total, empty = None, 0, 0.0, 0
        for t in range(months):
            last = t - delay
            if pol == "gated":
                refit = True
            else:
                Xl, yl, _ = data[last]
                refit = model is None or abs(model.predict_proba(Xl)[:, 1].mean() - yl.mean()) > trigger
            ts = kept(last) if refit else []
            if refit and not ts:             # the gate dropped the whole window: keep the deployed model
                empty += 1
            elif refit:
                model = F.fit_lr(np.vstack([data[u][0] for u in ts]), np.concatenate([data[u][1] for u in ts]))
                fits += 1
            Xt, _, pt = data[t]
            total += F.expected_profit(pt, model.predict_proba(Xt)[:, 1] > be, F.VALUE, F.COST, F.SAVE)
        out[pol] = {"total": total, "fits": fits, "empty": empty}
    return out


def mlops_a2(speeds=(1.0, 2.0), seeds=20) -> dict:
    """Shortfall against the oracle and mean number of retrainings of the gated-monthly and triggered policies,
    averaged over `seeds` seeds, at each drift speed; the retraining cost C (dollars) above which the triggered
    policy is cheaper overall: C* = (shortfall_triggered - shortfall_gated) / (fits_gated - fits_triggered)."""
    import numpy as np
    out = {}
    for sp in speeds:
        runs = [_ct_run(sp, s) for s in range(seeds)]
        oracle = float(np.mean([r["oracle"] for r in runs]))
        row = {"oracle": oracle}
        for pol in ("gated", "triggered"):
            row[pol] = {"short": oracle - float(np.mean([r[pol]["total"] for r in runs])),
                        "fits": float(np.mean([r[pol]["fits"] for r in runs])),
                        "empty": float(np.mean([r[pol]["empty"] for r in runs]))}
        row["gated_out"] = float(np.mean([r["gated_out"] for r in runs]))
        row["c_star"] = (row["triggered"]["short"] - row["gated"]["short"]) / (row["gated"]["fits"] - row["triggered"]["fits"])
        stuck = [r["gated"]["empty"] > 0 for r in runs]          # runs in which the gate dropped a whole window
        if any(stuck):
            rest = [r for r, st in zip(runs, stuck) if not st]
            short = {p: float(np.mean([r["oracle"] - r[p]["total"] for r in rest])) for p in ("gated", "triggered")}
            fits = {p: float(np.mean([r[p]["fits"] for r in rest])) for p in ("gated", "triggered")}
            row["stuck_runs"] = sum(stuck)
            row["stuck_short"] = float(np.mean([r["oracle"] - r["gated"]["total"] for r, st in zip(runs, stuck) if st]))
            row["rest_short"] = short["gated"]
            row["rest_c_star"] = (short["triggered"] - short["gated"]) / (fits["gated"] - fits["triggered"])
        out[sp] = row
    return out


def mlops_a3(before=0.18, after=0.25, tol=0.02) -> dict:
    """The incident's numbers against the chapter's calibration gate: the gap, the gate's tolerance, and the logit
    shift that would move a mean score of `before` to `after` if it were a constant shift at the mean."""
    import math
    logit = lambda v: math.log(v / (1 - v))
    return {"gap": after - before, "tol": tol, "ratio": (after - before) / tol, "logit_shift": logit(after) - logit(before)}


# ---------------------------------------------- deployment and serving
def deployment_serving_a1(replicas=range(1, 11), mu=20.0, slo=0.2, colds=(3, 1)) -> dict:
    """Highest utilisation that keeps the M/M/c p95 within `slo` for c = 1..10 (bisection on the load), and the
    chapter's autoscaling day rerun with a replica-dependent target: each minute the reactive policy asks for the fewest
    replicas c whose load share last minute stays within that c's highest utilisation (equivalently the chapter's
    `need`), with cold starts of 3 and 1 minutes; down-scaling waits 10 minutes as in the chapter."""
    import numpy as np
    from aiguide.serving import demand, need, violated
    from aiguide.system_design import p95
    rho = {}
    for c in replicas:
        lo, hi = 0.0, c * mu * (1 - 1e-9)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if p95(c, mid, mu) <= slo else (lo, mid)
        rho[c] = lo / (c * mu)
    minutes = np.arange(1440)
    lam = demand(minutes)
    base = demand(minutes, spike=False)
    out = {"rho": rho}
    for cold in colds:
        ready, cur, pending, low_since = np.zeros(1440, int), need(float(base[0])), [], None
        for m in range(1440):
            cur += sum(k for t, k in pending if t == m)
            pending = [(t, k) for t, k in pending if t > m]
            want = need(float(lam[m - 1] if m > 0 else lam[0]))
            coming = sum(k for _, k in pending)
            if want > cur + coming:
                pending.append((m + cold, want - cur - coming))
                low_since = None
            elif want < cur:
                low_since = m if low_since is None else low_since
                if m - low_since >= 10:
                    cur, low_since = want, None
            else:
                low_since = None
            ready[m] = cur
        bad = np.array([violated(int(c), float(l)) for c, l in zip(ready, lam)])
        spike = (minutes >= 1200) & (minutes < 1230)
        out[cold] = {"hours": float(ready.sum() / 60), "bad": int(bad.sum()), "bad_spike": int(bad[spike].sum()),
                     "bad_share": float(lam[bad].sum() / lam.sum()), "max": int(ready.max())}
    return out


def deployment_serving_a2(slo_tpot=0.030, peak=20_000.0, mean_share=0.4, api_per_m=0.60, floor=0.04) -> dict:
    """The chapter's self-hosting example. Break-even average load (share of peak) for 14 always-on GPUs; then an
    illustrative daily profile with the same 40% mean, load(h) = peak (floor + (1 - floor) sin^4(pi (h - 3) / 24)) at
    hourly midpoints (minimum at 3:00, peak at 15:00; the mean of sin^4 over 24 equally spaced points is exactly 3/8),
    with ceil(load / per-GPU throughput) GPUs each hour: GPU-hours, cost per day and per million tokens."""
    import math
    from aiguide.serving import GPU_HOUR, selfhost
    r = selfhost(slo_tpot, peak, mean_share, api_per_m)
    breakeven = r["day_cost"] / (peak * 86400 / 1e6 * api_per_m)
    loads = [peak * (floor + (1 - floor) * math.sin(math.pi * (h + 0.5 - 3) / 24) ** 4) for h in range(24)]
    gpus = [math.ceil(l / r["per_gpu"]) for l in loads]
    tokens = sum(loads) * 3600
    cost = sum(gpus) * GPU_HOUR
    return {"gpus": r["gpus"], "per_gpu": r["per_gpu"], "day_cost": r["day_cost"], "api_day": r["api_day"],
            "actual": r["actual"], "full": r["full"], "breakeven_share": breakeven,
            "profile_mean": sum(loads) / 24 / peak, "gpu_hours": sum(gpus), "min_gpus": min(gpus),
            "hourly_cost": cost, "hourly_per_m": cost / (tokens / 1e6), "tokens_m": tokens / 1e6,
            "saving": r["day_cost"] - cost}


def closed_loop_tester(connections=8, horizon=300.0, rate=50.0):
    """A closed-loop load tester with `connections` connections sharing an intended rate of `rate` requests/s (each
    connection intends one request every connections / rate seconds, staggered), against the chapter's stalled server
    (one FIFO server, 10 ms service, 1 s pause every 10 s). A connection sends its next request at the later of its
    intended time and the reply to its previous one. Latency from the actual send (what the tester reports) and from
    the intended send (corrected); percentiles in ms."""
    import numpy as np
    from aiguide.serving import LT_SERVICE, STALL, STALL_EVERY
    period = connections / rate
    nxt = [k / rate for k in range(connections)]              # intended time of each connection's next request
    free = [0.0] * connections                                # when each connection gets its previous reply
    t_server, measured, corrected = 0.0, [], []
    while True:
        sends = [max(nxt[k], free[k]) for k in range(connections)]
        k = int(np.argmin(sends))
        s = sends[k]
        if nxt[k] >= horizon:
            break
        t = max(t_server, s)
        if t % STALL_EVERY < STALL:
            t = (t // STALL_EVERY) * STALL_EVERY + STALL
        end = t + LT_SERVICE
        if end > (t // STALL_EVERY + 1) * STALL_EVERY:
            end += STALL
        t_server = end
        measured.append(end - s)
        corrected.append(end - nxt[k])
        free[k] = end
        nxt[k] += period
    q = lambda x, pct: float(np.quantile(x, pct)) * 1000
    return {"closed": {pct: q(measured, pct) for pct in (0.5, 0.95, 0.99, 0.999)},
            "corrected": {pct: q(corrected, pct) for pct in (0.5, 0.95, 0.99, 0.999)}, "sent": len(measured),
            "slow_closed": float(np.mean(np.array(measured) > 0.1)), "slow_corrected": float(np.mean(np.array(corrected) > 0.1))}


def deployment_serving_a3() -> dict:
    """The coordinated-omission experiment with 1 connection (reproduces the chapter's tester) and with 8 connections
    at the same intended total rate; the true open-loop percentiles from the chapter."""
    import numpy as np
    from aiguide.serving import LT_RATE, coordinated_omission, stalled_server
    r = coordinated_omission()
    rng = np.random.default_rng(0)                       # the chapter's open-loop arrivals, to count slow requests
    arrive = np.cumsum(rng.exponential(1 / LT_RATE, int(LT_RATE * 300 * 1.2)))
    arrive = arrive[arrive < 300]
    lat = stalled_server(arrive) - arrive
    slow_true = float(np.mean(lat > 0.1))
    return {"true": r["true"], "true_p95": float(np.quantile(lat, 0.95)) * 1000, 1: closed_loop_tester(1), 8: closed_loop_tester(8), "chapter_closed": r["closed"],
            "slow_true": slow_true}


# ---------------------------------------------- monitoring
def monitoring_a1(months=(0, 6, 12, 24, 36), covariate=1.0, n=5000, seed=0, depths=(3, 4)) -> dict:
    """The chapter's covariate-drift world (days since login +1 a month, p(y | x) unchanged) scored by decision trees of
    the given depths and by the logistic model, all trained on the reference month: regret (share of the oracle's
    expected profit lost) per month; the features each tree splits on and its login thresholds; the share of customers
    beyond the largest login threshold of the deepest tree in month 0 and in the last month."""
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    from aiguide import framing as F
    from aiguide.monitoring import month
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    Xr, yr, _ = month(-1, n, seed + 1)
    models = {"lr": F.fit_lr(Xr, yr)}
    out = {}
    for d in depths:
        tree = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xr, yr)
        models[d] = tree
        out[("features", d)] = sorted({int(f) for f in tree.tree_.feature if f >= 0})
        out[("login", d)] = sorted(float(t) for f, t in zip(tree.tree_.feature, tree.tree_.threshold) if f == 3)
    for name, m in models.items():
        out[name] = {}
        for t in months:
            X, _, p = month(t, n, seed, covariate=covariate)
            s = m.predict_proba(X)[:, 1]
            orc = F.expected_profit(p, p > be, F.VALUE, F.COST, F.SAVE)
            out[name][t] = (orc - F.expected_profit(p, s > be, F.VALUE, F.COST, F.SAVE)) / orc
    cut = max(out[("login", depths[-1])])
    out["beyond"] = {t: float(np.mean(month(t, n, seed, covariate=covariate)[0][:, 3] > cut)) for t in (months[0], months[-1])}
    out["logit_shift_last"] = 0.03 * covariate * months[-1]
    return out


def _pooled_run(hold, periods=8, seed=0, pooled=True):
    """`monitoring.feedback_run` for the holdout policy, but training on the holdouts of every period so far
    (`pooled`); the holdout is redrawn each period as in the chapter's code. Per period: regret and holdout cost."""
    import numpy as np
    from aiguide import framing as F
    X, _, p = F.p01_arrays()
    n = len(p)
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    profit = lambda c: F.expected_profit(p, c, F.VALUE, F.COST, F.SAVE)
    oracle = profit(p > be)
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < p).astype(int)
    q = F.fit_lr(X, y).predict_proba(X)[:, 1]
    Xs, ys, regret, cost = [], [], [], []
    for _ in range(periods):
        elig = q > be
        regret.append((oracle - profit(elig)) / oracle)
        h = rng.random(n) < hold
        contacted = elig & ~h
        cost.append((profit(elig) - profit(contacted)) / oracle)
        y = (rng.random(n) < p * (1 - F.SAVE * contacted)).astype(int)
        Xs, ys = (Xs if pooled else []) + [X[h]], (ys if pooled else []) + [y[h]]
        q = F.fit_lr(np.vstack(Xs), np.concatenate(ys)).predict_proba(X)[:, 1]
    return regret, cost


def monitoring_a2(holds=(0.01, 0.02, 0.05, 0.1), seeds=20, periods=8) -> dict:
    """Pooled-holdout retraining against the chapter's single-period holdout (10%): regret per period, mean regret
    over periods 2..8, mean holdout cost, and their sum (total loss), averaged over seeds; the intervention-aware
    policy's total for comparison (its holdout cost is 0)."""
    import numpy as np
    from aiguide.monitoring import feedback_run
    out = {}
    for hold in holds:
        runs = [_pooled_run(hold, periods, s) for s in range(seeds)]
        reg = np.mean([r[0] for r in runs], axis=0)
        cost = float(np.mean([np.mean(r[1]) for r in runs]))
        out[hold] = {"regret": reg.tolist(), "mean_regret": float(reg[1:].mean()), "cost": cost,
                     "total": float(reg[1:].mean()) + cost}
    single = [_pooled_run(0.1, periods, s, pooled=False) for s in range(seeds)]
    out["single10"] = float(np.mean([r[0] for r in single], axis=0)[1:].mean())
    aware = np.mean([feedback_run("aware", periods, s)["regret"] for s in range(seeds)], axis=0)
    out["aware"] = float(aware[1:].mean())
    return out


def monitoring_a3(z=2.0, slices=50, weeks=52, target=1.0) -> dict:
    """Expected false alarms per year for |z| > z on `slices` slices checked weekly: each check of a calibrated slice
    alarms with probability P(|Z| > z) whatever the correlation between checks, so the expectation is linear; the
    per-check level and threshold that would allow `target` expected false alarm a year."""
    import math
    from statistics import NormalDist
    one = math.erfc(z / math.sqrt(2))
    checks = slices * weeks
    alpha = target / checks
    return {"one": one, "checks": checks, "expected": checks * one, "per_week": slices * one,
            "alpha": alpha, "z_needed": NormalDist().inv_cdf(1 - alpha / 2)}


# ---------------------------------------------- GenAI evaluation
def genai_evaluation_a1(n=50, reported=0.97, conf=0.95) -> dict:
    """What the report's calibration set can support even taken at face value: with all `n` judge-passed answers
    confirmed by the labellers, the exact (Clopper-Pearson) one-sided upper bound on the disagreement rate is
    1 - (1 - conf)^(1/n) halved on each side, i.e. two-sided level `conf`; the implied lower bound on the share of
    judge-passed answers that are faithful (PPV), and the bounds on the true faithfulness rate
    reported * PPV <= pi <= reported * PPV + (1 - reported). No judge-failed answer was labelled, so Sp has no data."""
    upper = 1 - ((1 - conf) / 2) ** (1 / n)
    ppv_low = 1 - upper
    return {"upper": upper, "ppv_low": ppv_low, "pi_low": reported * ppv_low, "pi_high": reported + (1 - reported),
            "negatives": 0}


def genai_evaluation_a2(size=64, guess=True) -> dict:
    """The RAG chapter's knowledge base and 600 questions, answered by the 'guess' configuration (window 64, no
    rewriting, prior fallback) or by the rewritten pipeline. Questions clustered by product (the document holding the
    answer): accuracy, naive SE, clustered SE (the chapter's `clustered_se`), empirical design effect (ratio of
    variances), the one-way ANOVA intra-cluster correlation, the size-weighted mean cluster size m = sum n_i^2 / N,
    and 1 + (m - 1) rho."""
    import math
    from collections import Counter
    import numpy as np
    from aiguide import rag as R
    from aiguide.genai_eval import clustered_se
    kb = R.KnowledgeBase()
    qs = R.questions(kb)
    retr = R.Retriever(kb.store(size))
    k = max(1, 256 // size)
    prior = {a: Counter(kb.truth[p][a] for p in kb.truth if p.startswith("p")).most_common(1)[0][0]
             for a in ("warranty", "returns")}
    s = np.array([R.answer(q, retr, k, rewrite=not guess, latest=True, allowed={"public"},
                           fallback=prior[q["attribute"]] if guess else None)[0] == q["answer"] for q in qs], float)
    g = np.array([q["entity"] for q in qs])
    N = len(s)
    se_n = s.std(ddof=1) / math.sqrt(N)
    se_c = clustered_se(s, g)
    sizes = np.array([np.sum(g == c) for c in np.unique(g)])
    means = np.array([s[g == c].mean() for c in np.unique(g)])
    kc = len(sizes)
    msb = np.sum(sizes * (means - s.mean()) ** 2) / (kc - 1)
    msw = sum(((s[g == c] - s[g == c].mean()) ** 2).sum() for c in np.unique(g)) / (N - kc)
    n0 = (N - np.sum(sizes ** 2) / N) / (kc - 1)
    rho = (msb - msw) / (msb + (n0 - 1) * msw)
    m = float(np.sum(sizes ** 2) / N)
    return {"accuracy": float(s.mean()), "se_naive": se_n, "se_cluster": se_c, "deff": (se_c / se_n) ** 2,
            "rho": float(rho), "m": m, "deff_formula": 1 + (m - 1) * rho, "clusters": kc, "mean_size": N / kc,
            "max_size": int(sizes.max())}


def two_run_estimate(x1, x2):
    """Mean accuracy and between-question variance Var(p_i) from two independent runs on the same questions:
    E[x1 x2] = E[p^2], so Var(p) = mean(x1 x2) - mean^2 (mean taken over both runs)."""
    import numpy as np
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    m = (x1.mean() + x2.mean()) / 2
    return float(m), float(np.mean(x1 * x2) - m * m)


def gate_size(mean, var_p, drop=0.03, power=0.8, grid=None, reps=2000):
    """Smallest n on `grid` whose McNemar gate (the chapter's `gate_experiment`) blocks a true drop of `drop` in at
    least `power` of the runs; with the false-alarm rate (drop 0) measured at that n."""
    from aiguide.genai_eval import gate_experiment
    grid = grid or list(range(500, 5001, 100))
    for n in grid:
        pw = gate_experiment(n, drop, mean, var_p, reps)["mcnemar"]
        if pw >= power:
            return {"n": n, "power": pw, "false": gate_experiment(n, 0.0, mean, var_p, reps)["mcnemar"]}
    return None


def genai_evaluation_a3(n_items=500, mean=0.72, var_p=0.12, seed=7) -> dict:
    """A stand-in for 'two runs of a real system': two independent runs on `n_items` questions whose success
    probabilities are Beta with the given mean and variance (the solver replaces x1, x2 with their own runs). The
    estimated mean and Var(p), and the smallest evaluation set for a 3-point drop at 80% power, for the estimates and
    for the chapter's figure (mean 0.8, Var(p) 0.05); the discordant share 2 E[p(1 - p)] for both."""
    import numpy as np
    from aiguide.genai_eval import beta_params
    rng = np.random.default_rng(seed)
    a, b = beta_params(mean, var_p)
    p = rng.beta(a, b, n_items)
    x1, x2 = rng.random(n_items) < p, rng.random(n_items) < p
    m, v = two_run_estimate(x1, x2)
    disc = lambda mu, var: 2 * (mu * (1 - mu) - var)
    return {"mean": m, "var_p": v, "observed_disc": float(np.mean(x1 != x2)), "disc": disc(m, v),
            "chapter_disc": disc(0.8, 0.05), "own": gate_size(round(m, 3), round(v, 3)), "chapter": gate_size(0.8, 0.05)}


# ---------------------------------------------- model optimization
def model_optimization_a1(rise=0.005, n_params=6.7e9, prompt=2000) -> dict:
    """Numbers for reading the report: the loss increase that a perplexity rise of `rise` means; from the chapter's
    quantization table the per-tensor int4 excess loss against the float32 model and the perplexity rise it causes;
    the per-tensor int4 loss with one outlier; the roofline decode time per token (batch 1) at 16 and 4 bits and the
    compute-bound prefill time of a `prompt`-token prompt (unchanged by weight-only quantization)."""
    import math
    from aiguide import model_opt as M
    q = M.quantization_table(bits=(4,))
    o = M.outlier_experiment(bits=(4,))
    return {"loss_rise": math.log(1 + rise), "fp32": q["fp32"] - q["H"], "int4_tensor": q[(4, False)]["loss"] - q["H"],
            "int4_row": q[(4, True)]["loss"] - q["H"], "ppl_rise": math.exp(q[(4, False)]["loss"] - q["fp32"]) - 1,
            "outlier_tensor": o[(4, False)] - q["H"], "outlier_row": o[(4, True)] - q["H"],
            "decode16": M.decode_ms(n_params, 2), "decode4": M.decode_ms(n_params, 0.5),
            "prefill": M.prefill_seconds(n_params, prompt)}


def _train_masked(model, masks, data, steps_tokens, T=64, B=8, lr=3e-3, seed=0, warm=True):
    """Training loop of `pretraining.train_gpt` (AdamW, warm-up 20 steps then linear decay, random windows drawn by a
    generator seeded `seed`) applied to an existing model, re-applying the masks after every step."""
    import torch
    from aiguide import model_opt as M
    from aiguide import pretraining as pt
    mats = M.matrices(model)
    steps = (len(data) - 1) // (T * B)
    with pt.one_thread():
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (1 - s / steps))
        g = torch.Generator().manual_seed(seed)
        d = torch.from_numpy(data)
        with torch.no_grad():
            for w, m in zip(mats, masks):
                w.mul_(m)
        for _ in range(steps):
            idx = torch.randint(0, len(data) - T - 1, (B,), generator=g)
            batch = torch.stack([d[i:i + T + 1] for i in idx])
            loss = pt.next_token_loss(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for w, m in zip(mats, masks):
                    w.mul_(m)
        model.eval()
    return model, steps


def model_optimization_a2(final=0.7, schedule=(0.3, 0.5, 0.7), finetune_tokens=2 ** 18) -> dict:
    """On the chapter's GPT (excess loss over H): one-shot magnitude pruning to `final` then the chapter's fine-tuning
    (`finetune_masked`, 2^18 unseen tokens); iterative pruning along `schedule`, fine-tuning on the same tokens after
    every round; lottery ticket (Frankle and Carbin): the one-shot mask applied to the initial weights (the teacher's
    seed-0 initialisation) and trained from scratch with the teacher's own recipe on its 2^21 tokens; and, as the
    control, a fresh random initialisation (seed 1) trained the same way with the same mask. Training steps of each."""
    import copy
    import torch
    from aiguide import model_opt as M
    from aiguide import pretraining as pt
    from aiguide.inference import T_CTX
    from aiguide.mini_gpt import GPT, GPTConfig
    model, _, lang = M.teacher()
    tune = lang.train[2 ** 21 + 1: 2 ** 21 + 1 + finetune_tokens + 1]
    tune_steps = (len(tune) - 1) // (64 * 8)
    out = {"H": lang.H, "dense": M.test_loss(model, lang) - lang.H, "tune_steps": tune_steps}
    m = copy.deepcopy(model)
    masks = M.magnitude_masks(M.matrices(m), final)
    with torch.no_grad():
        for w, k in zip(M.matrices(m), masks):
            w.mul_(k)
    out["oneshot_before"] = M.test_loss(m, lang) - lang.H
    out["oneshot"] = M.test_loss(M.finetune_masked(m, masks, tune), lang) - lang.H
    m = copy.deepcopy(model)
    rounds = []
    for s in schedule:
        mk = M.magnitude_masks(M.matrices(m), s)
        with torch.no_grad():
            for w, k in zip(M.matrices(m), mk):
                w.mul_(k)
        before = M.test_loss(m, lang) - lang.H
        M.finetune_masked(m, mk, tune)
        rounds.append({"rho": s, "before": before, "after": M.test_loss(m, lang) - lang.H})
    out["iterative"] = rounds
    out["iter_kept"] = sum(int(k.sum()) for k in mk) / sum(k.numel() for k in mk)
    data = lang.train[: 2 ** 21 + 1]
    for name, seed in (("ticket", 0), ("random", 1)):
        torch.manual_seed(seed)
        init = GPT(GPTConfig(pt.V, T_CTX, 2, 4, 64))
        trained, steps = _train_masked(init, masks, data, None)
        out[name] = M.test_loss(trained, lang) - lang.H
    out["train_steps"] = steps
    return out


def model_optimization_a3(pairs=150, pair_cos=0.95, thresholds=(0.95, 0.925, 0.9, 0.875, 0.85, 0.8), seeds=(1, 2, 3),
                          c_call=1.0, c_wrong=20.0) -> dict:
    """The chapter's semantic-cache table for a world with more and closer confusable pairs: hit rate, wrong-answer
    rate and cost per query (mean over seeds) at each threshold, for the chapter's world and for the new one; the
    cost-optimal threshold of each, and whether any threshold reaches hit > 0.95 with wrong < 0.001. Also the mean
    cosine between paraphrases of one intent and between the two intents of a pair in the new world."""
    import numpy as np
    from aiguide import model_opt as M
    out = {}
    for name, kw in (("chapter", {}), ("hard", {"pairs": pairs, "pair_cos": pair_cos})):
        w = M.cache_world(**kw)
        rows = {}
        for th in thresholds:
            runs = [M.run_cache(w, th, seed=s) for s in seeds]
            r = {k: float(np.mean([x[k] for x in runs])) for k in ("hit", "wrong", "stored")}
            r["cost"] = M.cache_cost(r, c_call, c_wrong)
            rows[th] = r
        best = min(rows, key=lambda t: rows[t]["cost"])
        both = [t for t in rows if rows[t]["hit"] > 0.95 and rows[t]["wrong"] < 0.001]
        out[name] = {"rows": rows, "best": best, "both": both, "cos": M.cache_world_cosines(w)}
    return out
