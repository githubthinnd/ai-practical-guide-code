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


# ================================================================ [A] exercises (Appendix E)
def _spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------- Recommender [A]
def recommender_a2(n_users: int = 4000, n_items: int = 200, sigma: float = 1.0, seed: int = 0,
                   exposure_seed: int = 1) -> dict:
    """mnar_experiment with P(observed) = pi_r * e_i: the same ratings and uniform draws as the chapter (same seed), and
    an exposure e_i per item, lognormal with mean 1 and log-sd sigma, capped so that pi_r e_i <= 1. Item means: naive, IPS
    with the full propensity pi_r e_i and IPS with pi_r only; Spearman correlation with the true item means. Also the
    ranking by the number of observed 4-5 star ratings (a popularity count), which exposure does distort."""
    from aiguide.recsys import OBS_PROB, ips_mean, mnar_experiment
    rng = np.random.default_rng(seed)
    quality = rng.normal(0, 0.8, n_items)
    latent = quality[None, :] + rng.normal(0, 1.0, (n_users, n_items))
    R = np.clip(np.round(3 + latent), 1, 5).astype(int)
    pi = np.vectorize(OBS_PROB.get)(R)
    e = np.exp(np.random.default_rng(exposure_seed).normal(-sigma ** 2 / 2, sigma, n_items))
    e = np.minimum(e, 1 / max(OBS_PROB.values()))
    p = pi * e[None, :]
    obs = rng.random(R.shape) < p
    true_item = R.mean(0)
    n_obs = obs.sum(0)
    naive = np.array([R[obs[:, i], i].mean() for i in range(n_items)])
    ips_full = np.array([ips_mean(R[obs[:, i], i], p[obs[:, i], i]) for i in range(n_items)])
    ips_pi = np.array([ips_mean(R[obs[:, i], i], pi[obs[:, i], i]) for i in range(n_items)])
    likes = np.array([(R[obs[:, i], i] >= 4).sum() for i in range(n_items)])
    base = mnar_experiment(n_users, n_items, seed)
    return {"density": float(obs.mean()), "e_min": float(e.min()), "e_max": float(e.max()),
            "n_obs_min": int(n_obs.min()), "n_obs_median": float(np.median(n_obs)),
            "spearman_naive": _spearman(naive, true_item), "spearman_ips": _spearman(ips_full, true_item),
            "ips_gap": float(np.max(np.abs(ips_full - ips_pi))),
            "spearman_likes": _spearman(likes, true_item), "spearman_likes_e": _spearman(likes, e),
            "mae_naive": float(np.abs(naive - true_item).mean()), "mae_ips": float(np.abs(ips_full - true_item).mean()),
            "base_naive": base["spearman_naive"], "base_ips": base["spearman_ips"],
            "base_mae_ips": base["mae_ips"]}


def thompson_loop(rounds: int = 200, users_per_round: int = 500, n_items: int = 200, k: int = 5,
                  prior=(1.0, 1.0), seed: int = 0, ts_seed: int = 1) -> dict:
    """The chapter's feedback loop (same items: quality from the same seed) with Thompson sampling: each arriving user
    draws theta_i ~ Beta(a0 + clicks_i, b0 + shows_i - clicks_i) for every item and is shown the k largest; counts are
    updated after each round, as in feedback_loop."""
    from aiguide.recsys import gini
    rng = np.random.default_rng(seed)
    quality = rng.beta(2, 30, n_items)
    r2 = np.random.default_rng(ts_seed)
    clicks, shows = np.zeros(n_items), np.zeros(n_items)
    utility = []
    for _ in range(rounds):
        theta = r2.beta(prior[0] + clicks, prior[1] + shows - clicks, size=(users_per_round, n_items))
        slates = np.argpartition(-theta, k, axis=1)[:, :k]
        c = r2.random(slates.shape) < quality[slates]
        np.add.at(shows, slates.ravel(), 1)
        np.add.at(clicks, slates.ravel(), c.ravel())
        utility.extend(quality[slates].mean(1))
    best = np.argsort(-quality)[:10]
    return {"gini": gini(shows), "top10_discovered": float((shows[best] >= 100).mean()),
            "utility": float(np.mean(utility)), "utility_last": float(np.mean(utility[-users_per_round * 20:])),
            "oracle": float(np.sort(quality)[-k:].mean())}


def recommender_a3() -> dict:
    """Thompson sampling (uniform prior and the true Beta(2, 30) prior) against the chapter's eps = 0.05."""
    from aiguide.recsys import feedback_loop
    eps = feedback_loop(eps_values=(0.05,))
    return {"ts": thompson_loop(), "ts_informed": thompson_loop(prior=(2.0, 30.0)), "eps": eps[0.05],
            "oracle": eps["oracle_utility"]}


# ---------------------------------------------- Document AI [A]
def document_ai_a1(acc: float = 0.97, k: int = 10, half: float = 0.01) -> dict:
    """A 97% figure read per field and per document; precision, recall and F1 of the proximity extractor on unseen
    layouts (the chapter's experiment); documents needed for a +/- 1 point 95% interval at 97%."""
    from aiguide.docai import extraction_experiment
    r = extraction_experiment()["unseen"]["proximity"]
    return {"doc": acc ** k, "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
            "n": math.ceil(1.96 ** 2 * acc * (1 - acc) / half ** 2)}


def _find_value_by(boxes, is_label, pattern, max_dy=10, max_dx=60):
    """docai.find_value with the test `t in labels` replaced by a predicate on the box text."""
    import re
    best, best_d = None, math.inf
    for t, x0, y0, x1, y1 in boxes:
        if not is_label(t):
            continue
        for v, a0, b0, a1, b1 in boxes:
            if not re.fullmatch(pattern, v):
                continue
            right = a0 >= x1 and abs(b0 - y0) <= max_dy
            below = b0 >= y1 and abs(a0 - x0) <= max_dx
            d = a0 - x1 if right else b0 - y1 if below else math.inf
            if d < best_d:
                best, best_d = v, d
    return best


def label_similarity(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def fuzzy_extractor(tau: float = 0.45, negatives: bool = True):
    """Proximity extractor that also accepts an unseen label. Without negatives: a box is a label of field f if its best
    similarity to f's known labels is at least tau. With negatives: in addition, its most similar known label (over every
    field and the known non-target labels 'Cộng tiền hàng', 'Thuế GTGT') must belong to f."""
    from aiguide.docai import FIELDS, LABELS, PATTERNS
    known = [(l, f) for f in FIELDS for l in LABELS[f]] + [("Cộng tiền hàng", None), ("Thuế GTGT", None)]

    def is_label_of(f):
        def test(t):
            if t in LABELS[f]:
                return True
            sims = [(label_similarity(t, l), g) for l, g in known]
            s_f = max(s for s, g in sims if g == f)
            if s_f < tau:
                return False
            return max(sims)[1] == f if negatives else True
        return test

    def extract(boxes):
        return {f: _find_value_by(boxes, is_label_of(f), PATTERNS[f]) for f in FIELDS}
    return extract


def document_ai_a2(n: int = 300, seed: int = 0, tau: float = 0.45, shuffle: bool = False) -> dict:
    """The chapter's invoices (same generator and seed as extraction_experiment): precision, recall, F1 and number of
    wrongly filled fields of the proximity extractor and of the two fuzzy variants, on seen and unseen layouts. With
    shuffle, the boxes of each invoice are put in random order (OCR output has no fixed order): a tie in distance between
    two accepted labels is then broken at random instead of by the generator's box order."""
    from aiguide.docai import FIELDS, SEEN, UNSEEN, canonical, make_invoice, proximity_extractor
    rng = np.random.default_rng(seed)
    for tid in SEEN:                                      # the chapter draws one training invoice per seen template first
        make_invoice(tid, rng)
    methods = {"exact": proximity_extractor, "fuzzy": fuzzy_extractor(tau, negatives=False),
               "fuzzy_neg": fuzzy_extractor(tau, negatives=True)}
    out = {}
    order_rng = np.random.default_rng(seed + 100)
    for name, tids in (("seen", SEEN), ("unseen", UNSEEN)):
        stats = {m: {"tp": 0, "pred": 0, "wrong": 0} for m in methods}
        for i in range(n):
            boxes, gold = make_invoice(tids[i % len(tids)], rng)
            if shuffle:
                boxes = [boxes[j] for j in order_rng.permutation(len(boxes))]
            for m, fn in methods.items():
                p = fn(boxes)
                for f in FIELDS:
                    if p[f] is None:
                        continue
                    stats[m]["pred"] += 1
                    ok = canonical(f, p[f]) == gold[f]
                    stats[m]["tp"] += ok
                    stats[m]["wrong"] += not ok
        res = {}
        for m, s in stats.items():
            prec = s["tp"] / s["pred"]
            rec = s["tp"] / (3 * n)
            res[m] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec), "wrong": s["wrong"]}
        out[name] = res
    sims = {l: label_similarity("Số tiền phải trả", l) for l in ("Tổng tiền thanh toán", "Cộng tiền hàng")}
    sims["sub_vs_total"] = label_similarity("Cộng tiền hàng", "Tổng tiền thanh toán")
    out["sims"] = sims
    return out


def transpose_adjacent(v: int, rng) -> int:
    """Swap two adjacent different digits (a random such pair); a number without one is returned unchanged."""
    s = list(str(v))
    pairs = [i for i in range(len(s) - 1) if s[i] != s[i + 1] and not (i == 0 and s[1] == "0")]
    if not pairs:
        return v
    i = pairs[int(rng.integers(0, len(pairs)))]
    s[i], s[i + 1] = s[i + 1], s[i]
    return int("".join(s))


def separator_error(v: int, rng) -> int:
    """A misread thousands separator: the amount multiplied by 1000 or (last group dropped) divided by 1000."""
    return v * 1000 if rng.random() < 0.5 else v // 1000


def document_ai_a3(q: float = 0.02, n: int = 200000, seed: int = 0) -> dict:
    """arithmetic_check_experiment with each error type in turn (each amount wrong with probability q, independently):
    detected share of wrong invoices. Also the case where one misreading hits all three amounts of an invoice."""
    from aiguide.docai import amounts_consistent, arithmetic_check_experiment, corrupt
    kinds = {"digit": corrupt, "transpose": transpose_adjacent, "separator": separator_error,
             "times": lambda v, rng: v * 1000, "divide": lambda v, rng: v // 1000}
    out = {"chapter": arithmetic_check_experiment(q, n, seed)}
    for name, fn in kinds.items():
        rng = np.random.default_rng(seed)
        err = flagged = 0
        for _ in range(n):
            sub = int(rng.integers(100, 50000)) * 1000
            vat = round(sub * 0.10)
            tot = sub + vat
            got = [fn(v, rng) if rng.random() < q else v for v in (sub, vat, tot)]
            if got != [sub, vat, tot]:
                err += 1
                flagged += not amounts_consistent(*got)
        out[name] = {"error_rate": err / n, "detected": flagged / err, "missed": err - flagged}
    ms = np.arange(100, 50000)
    out["all_times"] = float(np.mean([not amounts_consistent(1000 * m * 1000, 100 * m * 1000, 1100 * m * 1000)
                                      for m in ms]))
    out["all_divide"] = float(np.mean([not amounts_consistent(int(m), int(100 * m) // 1000, int(1100 * m) // 1000)
                                       for m in ms]))
    return out


# ---------------------------------------------- Vision in industry [A]
def vision_a1(gains=(0.6, 0.8, 1.2, 1.4), target: float = 0.01, seed: int = 0) -> dict:
    """The base model (fixed normalization) with a threshold set for 1% false rejects on nominal good test images: false
    reject rate and recall when the illumination gain changes; the same for the augmented and per-image models."""
    from aiguide.vision import _data, base_model, scores
    _, (Xt, yt, _) = _data()
    models = {"fixed": (base_model(seed=seed), "fixed"), "per_image": (base_model(seed=seed, normalize="image"), "image"),
              "augmented": (base_model(seed=seed, augment=True), "fixed")}
    out = {}
    for name, (m, norm) in models.items():
        s0 = scores(m, Xt, norm)
        neg = np.sort(s0[yt == 0])
        thr = neg[int(np.ceil((1 - target) * len(neg))) - 1]
        out[name] = {}
        for g in (1.0,) + tuple(gains):
            s = scores(m, np.clip(Xt * g, 0, 1), norm)
            out[name][g] = {"fpr": float((s[yt == 0] > thr).mean()), "recall": float((s[yt == 1] > thr).mean())}
    return out


def multiscale_scores(X, models, factors, stats):
    """Per-scale patch-Gaussian scores, standardised by the mean and sd of the scale's scores on good training images,
    then the maximum over scales."""
    from aiguide.vision import anomaly_score
    z = []
    for (mu, prec), f, (m, s) in zip(models, factors, stats):
        raw = np.array([anomaly_score(_downsample(im, f), mu, prec, 3) for im in X])
        z.append((raw - m) / s)
    return np.max(z, axis=0), z


def _downsample(img, f):
    if f == 1:
        return img
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def vision_a2(n_good: int = 500, factors=(1, 2, 4), contrast: float = 0.15) -> dict:
    """anomaly_score on the image and on 2x and 4x block-averaged copies, 3 x 3 patch Gaussian per scale fitted on the
    chapter's n_good good images; AUROC on known defects and on the stain, per scale and for the standardised maximum."""
    from aiguide.vision import _data, add_novel, anomaly_score, auroc, fit_patch_gaussian
    (Xp, yp, _), (Xt, yt, _) = _data(contrast)
    good = Xp[yp == 0][:n_good]
    Xg = Xt[yt == 0]
    Xstain = add_novel(Xg, contrast, "stain", seed=8)
    models, stats = [], []
    for f in factors:
        g = np.array([_downsample(im, f) for im in good])
        mu, prec = fit_patch_gaussian(g, 3)
        models.append((mu, prec))
        tr = np.array([anomaly_score(im, mu, prec, 3) for im in g])
        stats.append((tr.mean(), tr.std()))
    s_t, z_t = multiscale_scores(Xt, models, factors, stats)
    s_g, z_g = multiscale_scores(Xg, models, factors, stats)
    s_s, z_s = multiscale_scores(Xstain, models, factors, stats)
    out = {"max": {"known": auroc(s_t[yt == 1], s_t[yt == 0]), "stain": auroc(s_s, s_g)}}
    for i, f in enumerate(factors):
        out[f] = {"known": auroc(z_t[i][yt == 1], z_t[i][yt == 0]), "stain": auroc(z_s[i], z_g[i])}
    return out


def vision_a3(rates=(0.001, 0.02), c_esc: float = 50.0, c_rej: float = 1.0, seed: int = 0) -> dict:
    """operating_points at other defect rates, and where inspection stops being cheaper than none: at (F, R) it is cheaper
    iff p R c_esc > (1 - p) F c_rej, i.e. p > F c_rej / (F c_rej + R c_esc). For the chapter's fixed least-cost threshold,
    and for the strictest threshold (no good test image above it), with F bounded by the rule of three."""
    from aiguide.vision import _data, base_model, operating_points, scores
    out = {"chapter": operating_points()}
    for p in rates:
        out[p] = operating_points(prevalence=p)
    b = out["chapter"]["best"]
    out["p_fixed"] = b["fpr"] * c_rej / (b["fpr"] * c_rej + b["recall"] * c_esc)
    _, (Xt, yt, _) = _data()
    s = scores(base_model(seed=seed), Xt)
    pos, neg = s[yt == 1], s[yt == 0]
    r0 = float((pos > neg.max()).mean())
    f_up = -math.log(0.05) / len(neg)
    out.update({"n_neg": len(neg), "recall_f0": r0, "f_up": f_up,
                "p_strict": f_up * c_rej / (f_up * c_rej + r0 * c_esc)})
    return out


# ---------------------------------------------- AI strategy [A]
def ai_strategy_a1(rhos=(0.0, 0.5, 1.0), sims: int = 100_000, seed: int = 0, data=(0, 1, 5),
                   diversified=(0, 2, 3, 4)) -> dict:
    """The chapter's three portfolios with the successes of the three data projects (retention, forecast, recommender)
    correlated through a Gaussian copula: z_i = sqrt(rho) Z + sqrt(1 - rho) e_i, success iff Phi(z_i) < p_i. Marginal
    success probabilities, hence expected values, are unchanged; P(loss) and 5th percentile change."""
    from scipy.stats import norm
    from aiguide.strategy import PROJECTS, portfolio_table
    plans = {k: v["projects"] for k, v in portfolio_table().items()}
    plans["diversified"] = list(diversified)            # one data project only: retention, documents, vision, invoices
    probs = np.array([p[2] for p in PROJECTS])
    vals = np.array([p[3] for p in PROJECTS])
    costs = np.array([p[1] for p in PROJECTS])
    out = {"plans": plans}
    for rho in rhos:
        rng = np.random.default_rng(seed)
        u = rng.random((sims, len(PROJECTS)))
        Z = rng.normal(size=(sims, 1))
        e = rng.normal(size=(sims, len(data)))
        u[:, list(data)] = norm.cdf(math.sqrt(rho) * Z + math.sqrt(1 - rho) * e)
        win = u < probs
        out[rho] = {}
        for name, idx in plans.items():
            pay = (win[:, idx] * vals[idx]).sum(1) - costs[idx].sum()
            out[rho][name] = {"expected": float(pay.mean()), "p_loss": float((pay < 0).mean()),
                              "p5": float(np.quantile(pay, 0.05)), "sd": float(pay.std())}
    return out


def staggered_did(seed: int = 0, cohorts=(6, 10, 14, 18), effect: float = -1.0, trend: float = -0.15,
                  branches: int = 8, months: int = 24, noise: float = 0.6) -> float:
    """The chapter's DiD world with the eight branches adopting at four times (two each, assigned at random). Estimate:
    for each cohort g and month t >= s_g with some branch not yet treated at t, ATT(g, t) = (y_g,t - y_g,pre) - (y_N,t -
    y_N,pre), N = branches adopting after t, pre = months before s_g; the mean over all (g, t) cells."""
    rng = np.random.default_rng(seed)
    t = np.arange(months)
    level = rng.normal(0, 1, branches)
    season = 0.5 * np.sin(2 * np.pi * t / 12)
    y = 12 + level[:, None] + trend * t + season + rng.normal(0, noise, (branches, months))
    start = rng.permutation(np.repeat(cohorts, branches // len(cohorts)))
    y += effect * (t[None, :] >= start[:, None])
    cells = []
    for s in cohorts:
        g = start == s
        for tt in range(s, months):
            nyt = start > tt
            if not nyt.any():
                break
            cells.append((y[g, tt].mean() - y[g, :s].mean()) - (y[nyt, tt].mean() - y[nyt, :s].mean()))
    return float(np.mean(cells)), len(cells)


def ai_strategy_a2(seeds: int = 200) -> dict:
    from aiguide.strategy import did_seeds
    est = np.array([staggered_did(s)[0] for s in range(seeds)])
    two = did_seeds(seeds)["did"]
    noise_free = staggered_did(0, noise=0.0)[0]
    return {"mean": float(est.mean()), "sd": float(est.std(ddof=1)), "cells": staggered_did(0)[1],
            "two_mean": two["mean"], "two_sd": two["sd"], "noise_free": noise_free}


def ai_strategy_a3(minutes: float = 2.8, tickets: int = 40_000, seeds: int = 200) -> dict:
    """The report's conversion, the trend share of the before/after figure, and the figure rewritten with the DiD
    estimate of the chapter (mean and 95% band over seeds), for full adoption and for the half of branches deployed."""
    from aiguide.strategy import did_seeds
    d = did_seeds(seeds)
    eff, sd = -d["did"]["mean"], d["did"]["sd"]
    lo, hi = eff - 1.96 * sd, eff + 1.96 * sd
    return {"report_hours": minutes * tickets / 60, "trend": 0.15 * 12, "naive": -d["naive"]["mean"], "effect": eff,
            "sd": sd, "lo": lo, "hi": hi, "hours": eff * tickets / 60, "hours_lo": lo * tickets / 60,
            "hours_hi": hi * tickets / 60, "hours_half": eff * tickets / 2 / 60}


# ---------------------------------------------- Capstone [A]
def capstone_a1(drop: float = 0.15, seed: int = 0) -> dict:
    """Save rate that alone explains a 15% fall of the campaign's profit against the holdout (model policy, same
    contacts), and the chapter's concept-drift row for comparison."""
    from aiguide.capstone import campaign_experiment, capacity_policy, concept_drift_experiment
    X, y, p = p01_arrays_cached()
    tr, te = split_cached(len(y), seed)
    from aiguide.framing import COST, SAVE, VALUE, break_even, fit_lr
    q = fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pt = p[te]
    c = capacity_policy(q, int(0.10 * len(te)), break_even(VALUE, COST, SAVE))
    sum_p = float(pt[c].sum())
    profit = SAVE * VALUE * sum_p - COST * c.sum()
    s_new = ((1 - drop) * profit + COST * c.sum()) / (VALUE * sum_p)
    cd = concept_drift_experiment(seed)
    return {"profit": profit, "chapter_profit": campaign_experiment(seed=seed)["model"]["profit"],
            "sum_p": sum_p, "s_new": s_new, "s_rel": 1 - s_new / SAVE, "target": (1 - drop) * profit,
            "cd_rate": cd["true_rate_after"], "cd_score": cd["mean_score"],
            "cd_loss": cd["profit_oracle"] - cd["profit_stale"]}


def p01_arrays_cached():
    from aiguide.framing import p01_arrays
    return p01_arrays()


def split_cached(n, seed):
    from aiguide.framing import split
    return split(n, seed)


def capstone_a2() -> dict:
    from aiguide.capstone import RUBRIC
    return {"points": list(RUBRIC.values()), "total": sum(RUBRIC.values())}


def capstone_a3(target_auc: float = 0.75, b: float = 0.03, draws: int = 400, seed: int = 0) -> dict:
    """A retention-offer flag recorded before the cancellation request, modelled as a signal O with P(O = 1 | churn) = a
    and P(O = 1 | stay) = b, conditionally independent of the other columns given the outcome. The new true probability
    is p' = P(churn | x, O). O is drawn given the observed test outcome, so a = b gives back the chapter's ceiling (AUC
    0.693). Choose a so that the mean test AUC of p' is 0.75; expected profit of the capacity policy on p' (150 calls,
    break-even threshold), averaged over draws of O, against the chapter's model and ceiling."""
    from sklearn.metrics import roc_auc_score
    from aiguide.capstone import campaign_experiment, capacity_policy
    from aiguide.framing import COST, SAVE, VALUE, break_even, expected_profit
    X, y, p = p01_arrays_cached()
    _, te = split_cached(len(y), 0)
    pt, yt = p[te], y[te]
    be, cap = break_even(VALUE, COST, SAVE), int(0.10 * len(te))

    def run(a, n):
        rng = np.random.default_rng(seed)
        aucs, profits = [], []
        for _ in range(n):
            o = rng.random(len(pt)) < np.where(yt == 1, a, b)
            lr1, lr0 = a / b, (1 - a) / (1 - b)
            odds = pt / (1 - pt) * np.where(o, lr1, lr0)
            pn = odds / (1 + odds)
            aucs.append(roc_auc_score(yt, pn))
            profits.append(expected_profit(pn, capacity_policy(pn, cap, be), VALUE, COST, SAVE))
        return float(np.mean(aucs)), float(np.mean(profits))
    lo, hi = b, 0.999
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid, 60)[0] < target_auc else (lo, mid)
    a = (lo + hi) / 2
    auc, profit = run(a, draws)
    base_auc, base_profit = run(b, draws)
    camp = campaign_experiment()
    return {"a": a, "auc": auc, "profit": profit, "base_auc": base_auc, "base_profit": base_profit,
            "model_profit": camp["model"]["profit"], "oracle_profit": camp["oracle"]["profit"],
            "gain": profit - camp["oracle"]["profit"], "lr1": a / b}
