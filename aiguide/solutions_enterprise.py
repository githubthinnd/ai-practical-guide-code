"""Worked answers to the [C] exercises of the part "Enterprise AI in Practice" (Appendix E).

Each function computes the numbers printed in book/appendices/solutions/enterprise/{vi,en}.tex, calling the chapter's
own functions where the exercise refers to them (recsys, docai, vision, strategy, capstone, genai_eval, governance).
"""
import math


# ---------------------------------------------- recommender systems
RATING_PROB = (0.01, 0.02, 0.04, 0.08, 0.16)     # P(observed | rating r), r = 1..5, as in the chapter's example


def recommender_c1(dist=(0.1, 0.2, 0.4, 0.2, 0.1), cells=1_000_000) -> dict:
    """True mean, mean of observed ratings, and the chapter's IPS estimator on an exact population of `cells` cells
    (every count below is an integer, so the observed sample is exact rather than simulated)."""
    from aiguide.recsys import ips_mean
    r = range(1, 6)
    true = sum(k * d for k, d in zip(r, dist))
    w = [d * p for d, p in zip(dist, RATING_PROB)]
    observed = sum(k * x for k, x in zip(r, w)) / sum(w)
    counts = [round(cells * x) for x in w]
    values, props = [], []
    for k, c, p in zip(r, counts, RATING_PROB):
        values += [k] * c
        props += [p] * c
    return {"true": true, "weights": w, "num": sum(k * x for k, x in zip(r, w)), "den": sum(w),
            "observed": observed, "counts": counts, "ips": ips_mean(values, props)}


CANDIDATE_RECALL = {10: 0.255, 20: 0.322, 50: 0.363, 100: 0.386, 200: 0.389}    # chapter table, catalogue of 500


def recommender_c2(catalogue=5_000_000, budget_ms=80.0, retrieval_ms=8.0, per_item_us=30.0, rerank_ms=2.0,
                   table_catalogue=500) -> dict:
    """Largest K the ranking stage can score within the latency budget, its share of the catalogue, and the K with the
    same share in the chapter's 500-item experiment."""
    left = budget_ms - retrieval_ms - rerank_ms
    k = math.floor(left * 1000 / per_item_us)
    share = k / catalogue
    return {"left_ms": left, "k": k, "share": share, "k_equiv": share * table_catalogue,
            "smallest_share": min(CANDIDATE_RECALL) / table_catalogue,
            "k_for_100": 100 / table_catalogue * catalogue}


def recommender_c3() -> dict:
    """The chapter's five log rows plus two: action 1, click 1, logging probability 0.5 and 0.1."""
    from aiguide.recsys import ips_value
    actions = [0, 1, 1, 2, 1, 1, 1]
    clicks = [1, 0, 1, 1, 0, 1, 1]
    prob = [0.8, 0.1, 0.1, 0.1, 0.1, 0.5, 0.1]
    ips, snips = ips_value(actions, clicks, prob, [1] * len(actions))
    return {"ips": ips, "snips": snips, "num": 10 + 2 + 10, "den": 10 + 10 + 10 + 2 + 10, "n": len(actions)}


# ---------------------------------------------- document AI
def document_ai_c1(header=6, lines=8, per_line=4, acc=0.99) -> dict:
    k = header + lines * per_line
    return {"fields": k, "all": acc ** k, "header": acc ** header}


def document_ai_c2() -> dict:
    """Smallest contract probability p2 for which a document with posterior (0, p2, 0, 1 - p2, 0) goes to legal
    (queue 1): expected costs 1 - p2 (legal) against 10 p2 (quotes); checked with the chapter's min_cost_route."""
    import numpy as np
    from aiguide.docai import ROUTE_COST, min_cost_route
    p_star = 1 / 11

    def route(p2):
        return min_cost_route(np.array([0, p2, 0, 1 - p2, 0]), ROUTE_COST)
    return {"p_star": p_star, "below": route(p_star - 1e-6), "above": route(p_star + 1e-6),
            "costs_at_0.1": (np.array([0, 0.1, 0, 0.9, 0]) @ ROUTE_COST).tolist()}


def document_ai_c3(p=0.03, digits=10, lookalike=0.5) -> dict:
    """Error rate slipping through double entry, uniform errors (chapter formula), and when a share `lookalike` of the
    errors replaces a digit (position uniform) by its single look-alike digit; the rest are uniform."""
    uniform = p ** 2 / (9 * digits)
    a, u = lookalike, 1 - lookalike
    # given both entries err: same position (1/m) and same replacement digit
    same = (a * a * 1 + 2 * a * u * (1 / 9) + u * u * (1 / 9)) / digits
    return {"uniform": uniform, "per_million": uniform * 1e6, "same_given_both": same,
            "uniform_same": 1 / (9 * digits), "lookalike": p ** 2 * same, "lookalike_per_million": p ** 2 * same * 1e6,
            "factor": same * 9 * digits}


# ---------------------------------------------- vision in manufacturing
def vision_industry_c1(recall=0.95, fpr=0.02, rates=(0.001, 0.01, 0.05), parts=1_000_000) -> dict:
    from aiguide.vision import ppv
    return {p: {"ppv": ppv(p, recall, fpr), "escape": parts * p * (1 - recall), "reject": parts * (1 - p) * fpr,
                "caught": parts * p * recall} for p in rates}


def vision_industry_c2(h=2048, w=2448, tile=224, stride=192, tau_ms=2.5, t0_ms=100.0) -> dict:
    from aiguide.vision import n_tiles
    n = n_tiles(h, w, tile, stride)
    total = n * tau_ms + t0_ms
    return {"rows": math.ceil((h - tile) / stride) + 1, "cols": math.ceil((w - tile) / stride) + 1, "tiles": n,
            "total_ms": total, "per_min": 60000 / total, "per_min_floor": math.floor(60000 / total)}


def vision_industry_c3(defect_mm=0.2, pixels=4, fov_mm=300.0, speed_mm_s=1200.0, max_blur=0.5) -> dict:
    from aiguide.vision import blur_pixels
    delta = defect_mm / pixels
    t = max_blur * delta / speed_mm_s
    return {"delta": delta, "pixels": fov_mm / delta, "exposure_s": t, "exposure_us": t * 1e6,
            "blur_check": blur_pixels(speed_mm_s, t, delta)}


# ---------------------------------------------- AI strategy
def ai_strategy_c1(cost=5.0, p=0.4, value=20.0, gate=1.0, caught=0.5) -> dict:
    """Expected net value with and without a stage gate that costs `gate` and stops a share `caught` of the failures
    before the remaining cost is spent."""
    base = p * value - cost
    go = p + (1 - p) * (1 - caught)                 # probability of spending the main cost
    gated = -gate - go * cost + p * value
    return {"base": base, "ratio": p * value / cost, "go": go, "gated": gated, "gain": gated - base,
            "spend": gate + go * cost, "ratio_gated": p * value / (gate + go * cost)}


def ai_strategy_c2() -> dict:
    """Full adoption from month 1: monthly net benefit, payback month and 36-month NPV with the chapter's npv."""
    import numpy as np
    from aiguide.strategy import ASSISTANT, npv, steady_month
    m = steady_month()
    flows = [-ASSISTANT["build"]] + [m] * ASSISTANT["months"]
    cum = np.cumsum(flows)
    payback = next(t for t, v in enumerate(cum) if v > 0)
    rate_m = (1 + ASSISTANT["rate"]) ** (1 / 12) - 1
    annuity = (1 - (1 + rate_m) ** -36) / rate_m
    return {"monthly": m, "cum": cum[:4].tolist(), "payback": payback, "npv": npv(flows, ASSISTANT["rate"]),
            "rate_m": rate_m, "annuity": annuity}


def ai_strategy_c3() -> dict:
    from aiguide.strategy import did
    return {"did": did(10, 8, 10, 9), "before_after": 8 - 10, "trend": 9 - 10}


# ---------------------------------------------- capstone
def capstone_c1(cost=150.0, save=0.25, seed=0) -> dict:
    """New break-even and the capacity-limited model policy of the chapter (150 calls, 1500 test customers) under the
    new economics, against the original."""
    from aiguide.capstone import capacity_policy
    from aiguide.framing import VALUE, break_even, expected_profit, fit_lr, p01_arrays, split
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    q = fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    cap = int(0.10 * len(te))
    be_new = break_even(VALUE, cost, save)
    old = capacity_policy(q, cap, break_even(VALUE, 100.0, 0.3))
    new = capacity_policy(q, cap, be_new)
    top = sorted(q, reverse=True)
    return {"be": be_new, "capacity": cap, "old_contacted": int(old.sum()), "new_contacted": int(new.sum()),
            "q_at_capacity": float(top[cap - 1]), "above_be": int((q > be_new).sum()),
            "profit_new": expected_profit(p[te], new, VALUE, cost, save)}


def capstone_c2(spec=0.90) -> dict:
    from aiguide.capstone import llm_and_online_plan
    base = llm_and_online_plan()
    new = llm_and_online_plan(spec=spec)
    return {"corrected": new["corrected"], "items": new["items"], "num": 0.88 + spec - 1, "den": 0.95 + spec - 1,
            "old_corrected": base["corrected"], "old_items": base["items"]}


def capstone_c3(target=0.01) -> dict:
    from aiguide.governance import audit_n, audit_upper
    n = audit_n(target)
    return {"n": n, "exact": math.log(0.05) / math.log(1 - target), "upper_n": audit_upper(0, n),
            "upper_prev": audit_upper(0, n - 1), "rule": 3 / target, "minus_ln": -math.log(0.05)}


# ================================================================ [N] exercises (Appendix E)
import numpy as np  # noqa: E402  (the [C] helpers above import it locally)

# ---------------------------------------------- Recommender [N]
def ips_variance(rho: float, mu: float, n: int = 1) -> float:
    """Variance of the IPS estimate from n log lines when the target action has logging probability mu and reward
    Bernoulli(rho): (rho/mu - rho^2)/n."""
    return (rho / mu - rho * rho) / n


def recommender_n1(reps: int = 400_000, rho: float = 0.3, mu: float = 0.2, seed: int = 0) -> dict:
    """Monte Carlo check of mean and variance of one IPS term; theoretical standard deviations of the chapter's
    experiment (target value from the chapter's own generator, logging probability eps/10 of the target action)."""
    from aiguide.recsys import ope_experiment
    rng = np.random.default_rng(seed)
    match = rng.random(reps) < mu
    r = rng.random(reps) < rho
    z = match * r / mu
    v = ope_experiment(eps_values=())["true_value"]
    sd = {eps: math.sqrt(ips_variance(v, eps / 10, 20000)) for eps in (0.05, 0.2, 1.0)}
    return {"mc_mean": float(z.mean()), "mc_var": float(z.var()), "var": ips_variance(rho, mu), "value": v, "sd": sd,
            "rel_005": sd[0.05] / v}


def recommender_n2(users: int = 3, items: int = 6, seed: int = 0) -> dict:
    """Large-batch limit of the uncorrected in-batch softmax: per user, loss(l) = -sum_j P_j l_j + log sum_j q_j e^{l_j}.
    Minimise it numerically from zero logits and compare with s - log q (up to a constant per user)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(users, items))
    q = rng.dirichlet(np.ones(items))
    worst, worst_corr = 0.0, 0.0
    for u in range(users):
        P = np.exp(s[u]) / np.exp(s[u]).sum()
        loss = lambda l, c=0.0: -P @ l + np.log(np.sum(q * np.exp(l - c * np.log(q))))
        for corr in (0.0, 1.0):
            res = minimize(lambda l: loss(l, corr), np.zeros(items), method="BFGS", options={"gtol": 1e-10})
            target = s[u] - np.log(q) if corr == 0.0 else s[u]
            diff = res.x - target
            err = float(np.max(np.abs(diff - diff.mean())))
            if corr == 0.0:
                worst = max(worst, err)
            else:
                worst_corr = max(worst_corr, err)
    return {"uncorrected_err": worst, "corrected_err": worst_corr}


def recommender_n3(users: int = 30, items: int = 40, d: int = 5, alpha: float = 20.0, lam: float = 1.0,
                   seed: int = 0) -> dict:
    """wals_user against the full normal equations with C^u over every item, and operation counts for the chapter's
    world (1000 users, 500 items, d = 8, about 10^4 interactions)."""
    from aiguide.recsys import wals_user
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(items, d))
    worst = 0.0
    for _ in range(users):
        items_u = rng.choice(items, rng.integers(1, 8), replace=False)
        counts = rng.integers(1, 5, len(items_u))
        c = np.ones(items)
        c[items_u] += alpha * counts
        y = np.zeros(items)
        y[items_u] = 1.0
        full = np.linalg.solve(Q.T @ (c[:, None] * Q) + lam * np.eye(d), Q.T @ (c * y))
        worst = max(worst, float(np.max(np.abs(full - wals_user(Q, items_u, counts, alpha, lam)))))
    U, I, dd, omega = 1000, 500, 8, 1e4
    naive = U * I * dd ** 2
    fast = omega * dd ** 2 + (U + I) * dd ** 3
    return {"max_diff": worst, "naive": naive, "fast": fast, "ratio": naive / fast}


# ---------------------------------------------- Document AI [N]
def document_ai_n1(k: int = 10, trials: int = 2000, seed: int = 0) -> dict:
    """Jensen on random mixtures, and the chapter's example: same expected wrong fields, different document accuracy."""
    rng = np.random.default_rng(seed)
    worst = np.inf
    for _ in range(trials):
        pi = rng.dirichlet(np.ones(3))
        a = rng.random(3)
        kk = 1 + 9 * rng.random()
        worst = min(worst, float(pi @ a ** kk - (pi @ a) ** kk))
    pi, a = np.array([0.9, 0.1]), np.array([0.995, 0.85])
    abar = float(pi @ a)
    return {"min_gap": worst, "abar": abar, "clustered": float(pi @ a ** k), "independent": abar ** k,
            "wrong_fields": k * (1 - abar), "wrong_fields_clustered": float(pi @ (k * (1 - a)))}


def document_ai_n2(trials: int = 3000, K: int = 4, seed: int = 0) -> dict:
    """No rule based on p beats the argmin rule on expected cost: compare with every queue for random p and C; and the
    two-class threshold C_FP/(C_FP + C_FN)."""
    from aiguide.docai import min_cost_route
    rng = np.random.default_rng(seed)
    beaten = 0
    for _ in range(trials):
        p = rng.dirichlet(np.ones(K))
        C = rng.uniform(0, 10, (K, K))
        np.fill_diagonal(C, 0)
        j = min_cost_route(p, C)
        beaten += any(p @ C[:, jj] < p @ C[:, j] - 1e-12 for jj in range(K))
    cfp, cfn = 1.0, 4.0                                   # queue 0 = "positive"; C[1,0] = cost of a false positive
    C2 = np.array([[0.0, cfn], [cfp, 0.0]])
    t = cfp / (cfp + cfn)
    flips = [p1 for p1 in np.linspace(0, 1, 100001) if min_cost_route(np.array([p1, 1 - p1]), C2) == 0]
    return {"beaten": beaten, "threshold": t, "first_positive": float(min(flips))}


def invoice_lengths(m: int) -> tuple:
    S = 1000 * m
    return len(str(S)), len(str(100 * m)), len(str(S + 100 * m))


def undetected_patterns(m: int) -> dict:
    """All ways to put one-digit errors in two or three of (S, V, T) for S = 1000 m that pass amounts_consistent."""
    from aiguide.docai import amounts_consistent
    S = 1000 * m
    V = round(S * 0.10)
    T = S + V

    def changes(v):
        s = str(v)
        out = []
        for i, ch in enumerate(s):
            for dgt in "0123456789":
                if dgt != ch and not (i == 0 and dgt == "0"):
                    out.append(int(s[:i] + dgt + s[i + 1:]))
        return out

    found = {"SV": [], "ST": [], "VT": [], "SVT": []}
    cs, cv = changes(S), changes(V)
    ct = set(changes(T))
    for s2 in [S] + cs:
        for v2 in [V] + cv:
            t2 = s2 + v2
            if not amounts_consistent(s2, v2, t2):
                continue
            wrong = (s2 != S) + (v2 != V) + (t2 != T)
            if wrong < 2 or (t2 != T and t2 not in ct):
                continue
            key = ("S" if s2 != S else "") + ("V" if v2 != V else "") + ("T" if t2 != T else "")
            found[key].append((s2 - S, v2 - V, t2 - T))
    return found


def document_ai_n3(q: float = 0.02, n_invoices: int = 200_000, sample=(100, 101, 999, 1000, 5000, 9999, 10000,
                                                                       31415, 49999)) -> dict:
    """Undetected error patterns (checked by brute force on sample subtotals) and the exact probability that a wrong
    invoice passes, averaged over the chapter's subtotals S = 1000 m, m uniform on 100..49999."""
    patterns = {m: undetected_patterns(m) for m in sample}
    ms = np.arange(100, 50000)
    lens = np.array([invoice_lengths(int(m)) for m in ms], float)
    LS, LV, LT = lens.T
    two = q * q * (1 - q) * 5 / (81 * LS * LT)
    three = q ** 3 * 4 / (729 * LS * LV * LT)
    rate = float((two + three).mean())
    typical = q * q * (1 - q) * 5 / (81 * 8 * 8)
    return {"patterns": patterns, "rate": rate, "two_share": float(two.mean() / (two + three).mean()),
            "typical": typical, "expected": rate * n_invoices, "p_none": math.exp(-rate * n_invoices),
            "wrong": 1 - (1 - q) ** 3, "pass_given_wrong": rate / (1 - (1 - q) ** 3)}


# ---------------------------------------------- Vision in industry [N]
def vision_n1(c_esc: float = 50.0, c_rej: float = 1.0, rates=(0.005, 0.05), auc_shift: float = 1.0) -> dict:
    """Optimal ROC slope (1-p) c_rej / (p c_esc); check on a binormal ROC R(F) = Phi(a + Phi^-1(F)) that the cost
    minimiser over a fine grid has that slope."""
    from scipy.stats import norm
    out = {}
    F = np.linspace(1e-6, 1 - 1e-6, 400001)
    for p in rates:
        slope = (1 - p) * c_rej / (p * c_esc)
        R = norm.cdf(2.0 + norm.ppf(F))
        cost = p * (1 - R) * c_esc + (1 - p) * F * c_rej
        i = int(np.argmin(cost))
        dR = norm.pdf(2.0 + norm.ppf(F[i])) / norm.pdf(norm.ppf(F[i]))
        out[p] = {"slope": slope, "F_opt": float(F[i]), "slope_at_opt": float(dR)}
    return out


def vision_n2(g: float = 0.6, o: float = 0.1, seed: int = 0) -> dict:
    """Per-image standardisation is unchanged by I -> g I + o (g > 0) when nothing clips, and changed when it clips."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(0.2, 0.7, (32, 32))
    z = lambda x: (x - x.mean()) / x.std()
    clipped = np.clip(1.6 * img, 0, 1)
    return {"max_diff": float(np.max(np.abs(z(img) - z(g * img + o)))),
            "clip_diff": float(np.max(np.abs(z(img) - z(clipped))))}


def vision_n3(contrast: float = 0.15, max_w: int = 5, lengths=(1, 2, 4, 8), noise: float = 0.04) -> dict:
    """Peak of a vertical scratch of width w and contrast c after the chapter's horizontal box blur of length b."""
    from aiguide.vision import motion_blur
    worst = 0.0
    for w in range(1, max_w + 1):
        for b in range(1, 10):
            row = np.zeros(41, np.float32)
            row[20:20 + w] = contrast
            peak = float(motion_blur(row[None, None, :], b).max())
            worst = max(worst, abs(peak - contrast * min(1.0, w / b)))
    peaks = {b: contrast * min(1.0, 1 / b) for b in lengths}
    return {"max_err": worst, "peaks": peaks, "noise": noise}


# ---------------------------------------------- AI strategy [N]
def ai_strategy_n1(cases=((0.01, 0.30), (0.05, 0.30), (0.05, 0.50))) -> dict:
    """Peak of the Bass adoption rate: closed form against a fine grid of the chapter's bass_adoption."""
    from aiguide.strategy import bass_adoption
    out = {}
    for p, q in cases:
        t_star = math.log(q / p) / (p + q)
        ts = np.linspace(0, 40, 400001)
        F = np.array([bass_adoption(t, p, q) for t in ts[::100]])
        rate = np.diff(F) / (ts[100] - ts[0])
        t_grid = float((ts[::100][:-1] + ts[::100][1:])[np.argmax(rate)] / 2)
        out[(p, q)] = {"t_star": t_star, "F_star": bass_adoption(t_star, p, q), "closed_F": 0.5 - p / (2 * q),
                       "t_grid": t_grid}
    return out


def did_with_trends(beta_t: float = -0.05, beta_c: float = 0.0, effect: float = -1.0, trend: float = -0.15,
                    branches: int = 8, months: int = 24, start: int = 12, noise: float = 0.0, seed: int = 0) -> dict:
    """The chapter's DiD world with an extra group-specific trend beta_g t (treated beta_t, others beta_c)."""
    from aiguide.strategy import did
    rng = np.random.default_rng(seed)
    t = np.arange(months)
    level = rng.normal(0, 1, branches)
    season = 0.5 * np.sin(2 * np.pi * t / 12)
    treated = np.arange(branches) < branches // 2
    beta = np.where(treated, beta_t, beta_c)
    y = 12 + level[:, None] + trend * t + season + beta[:, None] * t + rng.normal(0, noise, (branches, months))
    y[treated, start:] += effect
    pre, post = slice(0, start), slice(start, months)
    est = did(y[treated, pre].mean(), y[treated, post].mean(), y[~treated, pre].mean(), y[~treated, post].mean())
    half = start // 2
    placebo = did(y[treated, :half].mean(), y[treated, half:start].mean(), y[~treated, :half].mean(),
                  y[~treated, half:start].mean())
    gap = t[post].mean() - t[pre].mean()
    return {"did": est, "placebo": placebo, "gap": gap, "bias": (beta_t - beta_c) * gap,
            "placebo_bias": (beta_t - beta_c) * (t[half:start].mean() - t[:half].mean())}


def ai_strategy_n2(seeds: int = 200) -> dict:
    """Noise-free check of the bias formula, and the mean over seeds with the chapter's noise (unbiased without trend)."""
    exact = did_with_trends()
    parallel = np.mean([did_with_trends(beta_t=0.0, noise=0.6, seed=s)["did"] for s in range(seeds)])
    tilted = np.mean([did_with_trends(noise=0.6, seed=s)["did"] for s in range(seeds)])
    return {"exact": exact, "parallel_mean": float(parallel), "tilted_mean": float(tilted)}


# ---------------------------------------------- Capstone [N]
def capstone_n1(seed: int = 0, reps: int = 20000) -> dict:
    """Outcome standard deviation of the realised uplift (model minus rule) of the chapter's campaign, against the
    bootstrap interval of the chapter, with a Monte Carlo check of the variance formula."""
    from aiguide.capstone import bootstrap_uplift, capacity_policy
    from aiguide.framing import COST, SAVE, VALUE, break_even, fit_lr, p01_arrays, split
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    q = fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pt, cap = p[te], int(0.10 * len(te))
    be = break_even(VALUE, COST, SAVE)
    rule = capacity_policy(X[te, 2] + 1e-3 * q, cap, 2.5)
    model = capacity_policy(q, cap, be)
    diff = model.astype(float) - rule.astype(float)
    var_r = VALUE ** 2 * SAVE * pt * (1 - SAVE * pt)
    var = float(np.sum(diff ** 2 * var_r))
    rng = np.random.default_rng(seed)
    saved = rng.random((reps, len(pt))) < SAVE * pt
    realised = ((VALUE * saved - COST) * diff).sum(1)
    d, ci = bootstrap_uplift(pt, model, rule)
    return {"differ": int(np.sum(diff != 0)), "sd": math.sqrt(var), "mc_sd": float(realised.std()),
            "mc_mean": float(realised.mean()), "uplift": d, "ci": ci, "boot_sd": (ci[1] - ci[0]) / (2 * 1.96)}


def capstone_n2(n: int = 200_000, seed: int = 0) -> dict:
    """Covariate shift with a well-specified and a misspecified model. True churn logit -3 + x^2; training x ~ U(0, 2),
    deployment x ~ U(-2, 0). Profit per customer 720 p - 100 (thousand dong) for the threshold policy of each model."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    sig = lambda z: 1 / (1 + np.exp(-z))
    xtr = rng.uniform(0, 2, n)
    ytr = rng.random(n) < sig(-3 + xtr ** 2)
    xnew = rng.uniform(-2, 0, n)
    pnew = sig(-3 + xnew ** 2)
    pstar = 100 / 720
    good = LogisticRegression(C=1e6, max_iter=2000).fit(np.c_[xtr, xtr ** 2], ytr)
    bad = LogisticRegression(C=1e6, max_iter=2000).fit(xtr[:, None], ytr)
    prof = lambda contact: float(np.mean(contact * (720 * pnew - 100)))
    return {"optimal": prof(pnew > pstar), "well": prof(good.predict_proba(np.c_[xnew, xnew ** 2])[:, 1] > pstar),
            "mis": prof(bad.predict_proba(xnew[:, None])[:, 1] > pstar), "pstar": pstar,
            "mis_contacted": float(np.mean(bad.predict_proba(xnew[:, None])[:, 1] > pstar)),
            "opt_contacted": float(np.mean(pnew > pstar))}
