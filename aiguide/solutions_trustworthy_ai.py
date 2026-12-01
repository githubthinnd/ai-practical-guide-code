"""Worked answers to the [C] exercises of the part "Trustworthy AI" (Appendix E).

Each function reproduces one exercise and returns every intermediate printed in book/appendices/solutions/trustworthy-ai.
Where an exercise names a chapter function (shapley, group_rates, integrated_gradients), that function is called here.
Needs numpy, scipy (audit bounds) and torch (integrated gradients).
"""
import math

import numpy as np

from aiguide import fairness as fair
from aiguide import governance as gov
from aiguide import interpret
from aiguide import security as sec


# ---------------------------------------------- Interpretability
def interpretability_c1() -> dict:
    f = lambda Z: 3 * Z[:, 0] + Z[:, 0] * Z[:, 1]
    x = np.array([2.0, 1.0])
    v = {"0": 0.0, "1": float(f(np.array([[2.0, 0.0]]))[0]), "2": float(f(np.array([[0.0, 1.0]]))[0]),
         "12": float(f(x[None, :])[0])}
    phi = interpret.shapley(f, x, np.zeros((1, 2)))
    return {"v": v, "phi": phi.tolist(), "sum": float(phi.sum())}


def interpretability_c2(alpha: float = 0.1) -> dict:
    idx = lambda n: math.ceil((n + 1) * (1 - alpha))
    return {"k19": idx(19), "k8": idx(8), "q19": float(interpret.conformal_quantile(np.arange(1.0, 20.0), alpha)),
            "q8": float(interpret.conformal_quantile(np.arange(1.0, 9.0), alpha)),
            "min_n": next(n for n in range(1, 100) if idx(n) <= n)}


def interpretability_c3(steps: int = 50) -> dict:
    import torch
    ig = interpret.integrated_gradients(lambda t: (t ** 2).sum(1), torch.tensor([3.0]), torch.tensor([0.0]), steps=steps)
    return {"ig": float(ig[0]), "grad_x_input": 3 * 2 * 3, "completeness": 3 ** 2 - 0 ** 2}


# ---------------------------------------------- Fairness and ethics
def _group(n, repaid, approved, approved_repaid, g):
    y = np.r_[np.ones(repaid), np.zeros(n - repaid)]
    a = np.r_[np.ones(approved_repaid), np.zeros(repaid - approved_repaid),
              np.ones(approved - approved_repaid), np.zeros(n - repaid - (approved - approved_repaid))]
    return y, a, np.full(n, g)


def exercise_data():
    """Group A (g=0): 80 applications, 50 repay, 40 approved of whom 36 repay. Group B (g=1): 40, 20, 12, 9."""
    parts = [_group(80, 50, 40, 36, 0), _group(40, 20, 12, 9, 1)]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


def fairness_ethics_c1() -> dict:
    y, a, g = exercise_data()
    rates = {k: {m: float(v) for m, v in r.items()} for k, r in fair.group_rates(y, a, g).items()}
    identity = {0: fair.fpr_from(50 / 80, rates[0]["ppv"], rates[0]["tpr"]),
                1: fair.fpr_from(20 / 40, rates[1]["ppv"], rates[1]["tpr"])}
    return {"rates": rates, "identity": identity}


def fairness_ethics_c2() -> dict:
    y, _, g = exercise_data()
    w = fair.reweigh(y, g)
    weights = {(k, c): float(w[(g == k) & (y == c)][0]) for k in (0, 1) for c in (1, 0)}
    base = {k: float((w[g == k] * y[g == k]).sum() / w[g == k].sum()) for k in (0, 1)}
    return {"weights": weights, "base": base}


def fairness_ethics_c3() -> dict:
    it, energy, co2 = fair.training_emissions(8, 0.4, 72, 1.1, 0.05)
    _, _, co2_old = fair.training_emissions(8, 0.4, 72, 1.58, 0.5)
    return {"it": it, "energy": energy, "co2": co2, "co2_old": co2_old, "ratio": co2_old / co2, "pue_ratio": 1.58 / 1.1}


# ---------------------------------------------- AI security
TREE_C1 = ("or",
           ("and", 0.30, 0.50, 0.6),            # branch 1 with the new AND leaf: the agent holds refund permission
           ("and", 0.20, ("or", 0.40, 0.10)),
           0.02)


def ai_security_c1() -> dict:
    d = sec.tree_defend(TREE_C1)
    return {"branch1": sec.tree_prob(TREE_C1[1]), "branch2": sec.tree_prob(TREE_C1[2]), "root": d["root"],
            "survive": 1 - d["root"], "old_root": sec.tree_prob(sec.TREE), "halved": d["halved"]}


def ai_security_c2(n: int = 120, target: float = 0.005) -> dict:
    exact, three = sec.rule_of_three(n)
    raw = math.log(0.05) / math.log(1 - target)
    need = math.ceil(raw)
    return {"exact": exact, "three": three, "raw": raw, "need": need, "more": need - n,
            "bound_need": sec.rule_of_three(need)[0], "bound_before": sec.rule_of_three(need - 1)[0],
            "three_need": 3 / target}


def ai_security_c3() -> dict:
    return {"miss_all": 0.10 * 0.20 * 0.30, "pass_all": 0.98 ** 3, "blocked": 1 - 0.98 ** 3}


# ---------------------------------------------- Privacy
def privacy_c1(n: int = 5000, epsilon: float = 0.2) -> dict:
    sens = 1 / n
    b = sens / epsilon
    return {"sens": sens, "b": b, "sd": math.sqrt(2) * b, "half95": b * math.log(20), "count_scale": 1 / epsilon}


def privacy_c2(total: float = 3.0, per_month: int = 12, months: int = 12) -> dict:
    q = per_month * months
    each = total / q
    return {"queries": q, "each": each, "scale": 1 / each, "half95": math.log(20) / each, "scale_one": 1 / total,
            "scale_parallel": months / total}


def privacy_c3() -> dict:
    out = {}
    for eps in (1.0, 0.1):
        out[eps] = {"exp": math.exp(-eps / 2), "acc": 1 - math.exp(-eps / 2) / 2,
                    "bound": math.exp(eps) / (1 + math.exp(eps))}
    return out


# ---------------------------------------------- Governance
def governance_c1(params: float = 1.2e11, tokens: float = 2e13) -> dict:
    flops = 6 * params * tokens
    return {"flops": flops, "over": flops > 1e25, "tokens_at": gov.tokens_at_threshold(params)}


def governance_c2(target: float = 0.03) -> dict:
    n0, n1 = gov.audit_n(target, 0), gov.audit_n(target, 1)
    return {"n0": n0, "n1": n1, "raw0": math.log(0.05) / math.log(1 - target), "upper0": gov.audit_upper(0, n0),
            "upper1": gov.audit_upper(1, n1), "upper1_before": gov.audit_upper(1, n1 - 1), "ratio": n1 / n0}


def governance_c3() -> dict:
    return {"large": gov.ceiling("obligations", 600e6), "sme": gov.ceiling("obligations", 20e6, sme=True),
            "breakeven": 15e6 / 0.03}


# ================================================================ [N] exercises (Appendix E)
# Each function checks a proved statement numerically on seeded examples, or computes the numbers a solution prints.

# ---------------------------------------------- Interpretability [N]
def interpretability_n1(d: int = 4, n_background: int = 7, seed: int = 0) -> dict:
    """Shapley values of a linear model with the chapter's interventional v(S) equal w_j (x_j - mean of background_j)."""
    rng = np.random.default_rng(seed)
    w0, w = float(rng.normal()), rng.normal(size=d)
    f = lambda Z: w0 + Z @ w
    x, B = rng.normal(size=d), rng.normal(size=(n_background, d))
    phi = interpret.shapley(f, x, B)
    closed = w * (x - B.mean(0))
    weights = sum(math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d) * math.comb(d - 1, s)
                  for s in range(d))
    return {"phi": phi, "closed": closed, "max_diff": float(np.max(np.abs(phi - closed))), "weight_sum": weights}


def conformal_coverage_exact(n: int, alpha: float) -> float:
    """P(s_{n+1} <= q_hat) for exchangeable distinct scores: k/(n+1) with k = ceil((n+1)(1-alpha)), or 1 if k > n."""
    k = math.ceil((n + 1) * (1 - alpha))
    return 1.0 if k > n else k / (n + 1)


def interpretability_n2(n: int = 9, alpha: float = 0.2, reps: int = 200_000, seed: int = 0) -> dict:
    """Exact coverage of split conformal and a Monte Carlo check with i.i.d. scores, using the chapter's quantile."""
    rng = np.random.default_rng(seed)
    s = rng.exponential(size=(reps, n + 1))
    k = math.ceil((n + 1) * (1 - alpha))
    q = np.sort(s[:, :n], axis=1)[:, k - 1]
    q0 = float(interpret.conformal_quantile(s[0, :n], alpha))
    return {"k": k, "exact": conformal_coverage_exact(n, alpha), "mc": float((s[:, n] <= q).mean()),
            "lower": 1 - alpha, "upper": 1 - alpha + 1 / (n + 1), "chapter_q_matches": q0 == float(q[0])}


def interpretability_n3(steps: int = 2000) -> dict:
    """Completeness of integrated gradients for a nonlinear F(x) = x1^2 x2 + sin(x3), with the chapter's function."""
    import torch
    F = lambda t: t[:, 0] ** 2 * t[:, 1] + torch.sin(t[:, 2])
    x, base = torch.tensor([1.5, -2.0, 0.7]), torch.tensor([0.2, 0.5, -1.0])
    ig = interpret.integrated_gradients(F, x, base, steps=steps)
    return {"sum_ig": float(ig.sum()), "delta": float(F(x[None])[0] - F(base[None])[0])}


# ---------------------------------------------- Fairness [N]
def fairness_ethics_n1(trials: int = 1000, seed: int = 0) -> dict:
    """The identity FPR = p/(1-p) (1-PPV)/PPV TPR on random confusion matrices; with PPV = 1 the FPR is 0."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        tp, fn, fp, tn = rng.integers(1, 200, 4)
        n = tp + fn + fp + tn
        p, tpr, fpr, ppv = (tp + fn) / n, tp / (tp + fn), fp / (fp + tn), tp / (tp + fp)
        worst = max(worst, abs(fpr - fair.fpr_from(p, ppv, tpr)))
    return {"max_error": worst, "fpr_at_ppv_one": fair.fpr_from(0.3, 1.0, 0.7)}


def fairness_ethics_n2(n: int = 5000, seed: int = 0) -> dict:
    """Weighted joint of (A, Y) under the chapter's reweigh() equals the product of the marginals."""
    rng = np.random.default_rng(seed)
    g = (rng.random(n) < 0.3).astype(int)
    y = (rng.random(n) < np.where(g == 1, 0.35, 0.6)).astype(int)
    w = fair.reweigh(y, g)
    err = max(abs(w[(g == a) & (y == c)].sum() / w.sum() - (g == a).mean() * (y == c).mean())
              for a in (0, 1) for c in (0, 1))
    return {"max_error": float(err), "total_weight": float(w.sum()), "n": n}


_KEYS = ("g", "z", "d", "p", "y", "recorded")


def selective_labels_loop(rounds: int = 5, per_round: int = 10000, explore: float = 0.0, flip: float = 0.15,
                          seed: int = 0) -> list:
    """Exercise fairness-ethics:n3. Round 1 uses the chapter's model without the group column (recorded labels, district
    kept). Each round a new batch of applicants arrives; those scoring >= 0.8 are approved, plus a random share `explore`
    of the rejected; only approved applicants reveal their (recorded) label. The next model is trained on all labelled
    applicants so far. Returned per round: approval rates of the model used in that round on the chapter's test set,
    labelled group-B applicants available after the round, and profit on the test set and of the batch decisions."""
    data = {k: fair.credit_data(n, s, flip=flip) for k, (n, s) in fair.SPLITS.items()}
    te = data["test"]
    f = fair.fit(data["train"], "recorded")
    rng = np.random.default_rng(seed)
    pool, out = [], []
    for r in range(rounds):
        score = f(te)
        ok = score >= fair.BAYES_THRESHOLD
        batch = fair.credit_data(per_round, 1000 + 100 * seed + r, flip=flip)
        approved = f(batch) >= fair.BAYES_THRESHOLD
        labelled = approved | (~approved & (rng.random(per_round) < explore))
        pool.append({k: batch[k][labelled] for k in _KEYS})
        P = {k: np.concatenate([b[k] for b in pool]) for k in _KEYS}
        out.append({"rate_a": float(ok[te["g"] == 0].mean()), "rate_b": float(ok[te["g"] == 1].mean()),
                    "labelled_b": int((P["g"] == 1).sum()), "labelled": int(len(P["g"])),
                    "test_profit": fair.expected_profit(te["p"], ok),
                    "batch_profit": fair.expected_profit(batch["p"], labelled)})
        f = fair.fit(P, "recorded")
    return out


def fairness_ethics_n3(seeds=(0, 1, 2, 3, 4), rounds: int = 5) -> dict:
    """Averages over seeds of the selective-labels loop: threshold only, 5% exploration, and no measurement bias."""
    out = {}
    for name, kw in (("threshold", {"explore": 0.0}), ("explore", {"explore": 0.05}),
                     ("threshold_noflip", {"explore": 0.0, "flip": 0.0})):
        runs = [selective_labels_loop(rounds=rounds, seed=s, **kw) for s in seeds]
        out[name] = {k: [float(np.mean([run[r][k] for run in runs])) for r in range(rounds)]
                     for k in runs[0][0]}
    return out


# ---------------------------------------------- AI security [N]
def ai_security_n1(d: int = 10, eps: float = 0.1, seed: int = 0) -> dict:
    """Worst l_inf perturbation over all 2^d vertices, exact second moment over all 2^d random signs, worst l2."""
    import itertools
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=d)))
    vals = eps * signs @ w
    l2 = eps * w / np.linalg.norm(w)
    rand_dirs = rng.normal(size=(20000, d))
    rand_dirs = eps * rand_dirs / np.linalg.norm(rand_dirs, axis=1, keepdims=True)
    return {"linf_max": float(vals.max()), "eps_l1": eps * float(np.abs(w).sum()),
            "second_moment": float(np.mean(vals ** 2)), "eps2_l2sq": eps ** 2 * float(w @ w),
            "l2_value": float(w @ l2), "eps_l2": eps * float(np.linalg.norm(w)),
            "l2_random_max": float((rand_dirs @ w).max()), "ratio_1024": 1024 / math.sqrt(1024)}


def boundary_point(label, x0, x1, eta):
    """Binary search on the segment [x0, x1] whose ends get different labels; returns a point within eta (in the
    segment parameter times its length) of the decision boundary and the number of label queries used."""
    lo, hi, q = 0.0, 1.0, 0
    s0 = label(x0)
    length = float(np.linalg.norm(x1 - x0))
    while (hi - lo) * length > eta:
        mid = (lo + hi) / 2
        q += 1
        if label(x0 + mid * (x1 - x0)) == s0:
            lo = mid
        else:
            hi = mid
    return x0 + (lo + hi) / 2 * (x1 - x0), q


def ai_security_n2(d: int = 6, eta: float = 1e-6, seed: int = 0) -> dict:
    """Label-only extraction of a linear model: d boundary points by binary search determine (w, b) up to scale."""
    rng = np.random.default_rng(seed)
    w, b = rng.normal(size=d), float(rng.normal())
    label = lambda x: float(np.sign(w @ x + b))
    pts, queries = [], 0
    while len(pts) < d:
        x0, x1 = rng.uniform(-3, 3, d), rng.uniform(-3, 3, d)
        queries += 2
        if label(x0) == label(x1):
            continue
        p, q = boundary_point(label, x0, x1, eta * np.linalg.norm(x1 - x0))
        pts.append(p)
        queries += q
    A = np.c_[np.array(pts), np.ones(d)]
    theta = np.linalg.svd(A)[2][-1]                      # null vector of [x, 1]: (w, b) up to scale
    true = np.r_[w, b] / np.linalg.norm(np.r_[w, b])
    theta = theta * np.sign(theta @ true)
    scaled_same = all(np.sign((3 * w) @ x + 3 * b) == label(x) for x in rng.uniform(-3, 3, (100, d)))
    return {"angle_error": float(np.linalg.norm(theta - true)), "queries_per_point": math.ceil(math.log2(1 / eta)),
            "scaled_same": scaled_same, "queries": queries}


# ---------------------------------------------- Privacy [N]
def privacy_n1(eps_grid=None) -> dict:
    """Best accuracy 1 - exp(-eps/2)/2 never exceeds e^eps/(1+e^eps); the gap equals x(1-x)^2/(2(1+x^2)), x = e^-eps/2.
    Also brute-force over thresholds with the exact Laplace CDF at b = 2 (the chapter's example)."""
    eps_grid = np.linspace(0.0, 10.0, 2001) if eps_grid is None else np.asarray(eps_grid)
    x = np.exp(-eps_grid / 2)
    acc, bound = 1 - x / 2, np.exp(eps_grid) / (1 + np.exp(eps_grid))
    gap = bound - acc
    b = 2.0
    cdf = lambda t: np.where(t < 0, 0.5 * np.exp(t / b), 1 - 0.5 * np.exp(-t / b))
    ts = np.linspace(-3, 4, 70001)
    accs = 0.5 * (cdf(ts) + 1 - cdf(ts - 1))              # decide "mu+1" when y > mu + t, with mu = 0
    return {"min_gap": float(gap.min()), "gap_formula_err": float(np.max(np.abs(gap - x * (1 - x) ** 2 / (2 * (1 + x ** 2))))),
            "best_t": float(ts[np.argmax(accs)]), "best_acc": float(accs.max()), "closed_b2": 1 - 0.5 * math.exp(-1 / (2 * b))}


def privacy_n2(steps: int = 500, epsilon: float = 2.0, delta: float = 1e-6) -> dict:
    """Noise multiplier for T steps of noisy gradient descent at (epsilon, delta) by zCDP."""
    from aiguide import privacy as P
    L = math.log(1 / delta)
    rho = (math.sqrt(L + epsilon) - math.sqrt(L)) ** 2
    sigma = math.sqrt(steps / (2 * rho))
    return {"L": L, "rho": rho, "sigma": sigma, "eps_back": P.zcdp_epsilon(steps, sigma, delta),
            "sigma_200_eps1": math.sqrt(200 / (2 * (math.sqrt(math.log(1e5) + 1) - math.sqrt(math.log(1e5))) ** 2))}


# ---------------------------------------------- Governance [N]
def governance_n1(alpha: float = 0.05, ns=(10, 59, 120, 299, 1000)) -> dict:
    """k = 0: Clopper-Pearson upper bound equals 1 - alpha^(1/n), lies below ln(1/alpha)/n, and n times it tends to it."""
    rows = {n: {"cp": gov.audit_upper(0, n, 1 - alpha), "closed": 1 - alpha ** (1 / n), "three": math.log(1 / alpha) / n}
            for n in ns}
    return {"rows": rows, "ln20": math.log(1 / alpha), "n_times_1e6": 1e6 * (1 - alpha ** (1 / 1e6))}


GOV_P_EDGES = (0.01, 0.05, 0.2, 0.5)
GOV_I_EDGES = (10, 100, 1000, 10000)


def governance_n2(M: float = 1000.0) -> dict:
    """A pair ranked the wrong way by the chapter's 5 x 5 matrix, and a pair with equal score and ratio M."""
    lvl = lambda p, i: (gov.matrix_level(p, GOV_P_EDGES), gov.matrix_level(i, GOV_I_EDGES))
    r1, r2 = (0.5, 100.0), (0.01, 100000.0)
    (a1, b1), (a2, b2) = lvl(*r1), lvl(*r2)
    s1, s2 = (0.001, 10000.0), (0.001, 10000.0 * M)       # same cell (1, 5)
    return {"levels1": (a1, b1), "levels2": (a2, b2), "score1": a1 * b1, "score2": a2 * b2,
            "loss1": r1[0] * r1[1], "loss2": r2[0] * r2[1], "same_cell": lvl(*s1) == lvl(*s2),
            "same_ratio": (s2[0] * s2[1]) / (s1[0] * s1[1])}


def recorded_logit_gap(p: float, flip: float = 0.15) -> float:
    """Log-odds gap between the true repayment probability p and the recorded one (1 - flip) p of group B."""
    q = (1 - flip) * p
    return math.log(p / (1 - p)) - math.log(q / (1 - q))


# ================================================================ [A] exercises (Appendix E)
# Experiments that train models are memoised in the tests (memo_module); every seed is an argument.
from aiguide import privacy  # noqa: E402

# ---------------------------------------------- Interpretability [A]
def interpretability_a1(boot: int = 10, n_background: int = 200, seed: int = 0) -> dict:
    """The customer of tab:interpretability:customer: predicted probability against the break-even threshold and the
    other test customers, the model's prediction as tenure alone moves, the tenure SHAP value of models refitted on
    bootstrap resamples of the training set, and the logistic model's contribution w_j (x_j - mean_j) for tenure."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from aiguide import framing as F
    X, y = interpret.p01_matrix()
    X = X[:, :6]
    tr, te = interpret.split(len(y), seed)
    gb = lambda rows: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(X[rows], y[rows])
    m = gb(tr)
    x = X[te][0]
    bg = X[tr][np.random.default_rng(seed).choice(len(tr), n_background, replace=False)]
    p_all = m.predict_proba(X[te])[:, 1]
    px = float(m.predict_proba(x[None])[0, 1])
    curve = {}
    for t in (18, 24, 27, 30, 33, 36):
        z = x.copy()
        z[0] = t
        curve[t] = float(m.predict_proba(z[None])[0, 1])
    boot_phi = []
    for s in range(boot):
        rows = np.random.default_rng(100 + s).choice(tr, len(tr), replace=True)
        mb = gb(rows)
        boot_phi.append(float(interpret.shapley(lambda Z: mb.decision_function(Z), x, bg)[0]))
    mu, sd = X[tr].mean(0), X[tr].std(0)
    lr = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
    w = lr.coef_[0] / sd
    return {"p": px, "base_p": float(1 / (1 + np.exp(-m.decision_function(bg).mean()))),
            "break_even": F.break_even(F.VALUE, F.COST, F.SAVE), "share_above": float((p_all > px).mean()),
            "true_p": float(1 / (1 + np.exp(-interpret.true_logit(np.r_[x, 0.0][None])[0]))), "curve": curve,
            "boot_phi": boot_phi, "boot_positive": int(sum(v > 0 for v in boot_phi)),
            "logistic_tenure": float(w[0] * (x[0] - bg[:, 0].mean())),
            "near30": int(((X[tr][:, 0] >= 25) & (X[tr][:, 0] <= 35)).sum())}


def ale_curve(predict, X, j, bins: int = 20):
    """Accumulated local effects of feature j (Apley and Zhu): quantile bins, average finite difference of the
    prediction across each bin over the points that fall in it, accumulated. Returns the bin edges and the curve."""
    e = np.quantile(X[:, j], np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(e, X[:, j], side="right") - 1, 0, bins - 1)
    eff = []
    for k in range(bins):
        S = X[idx == k]
        lo, hi = S.copy(), S.copy()
        lo[:, j], hi[:, j] = e[k], e[k + 1]
        eff.append(float((predict(hi) - predict(lo)).mean()))
    return e, np.r_[0.0, np.cumsum(eff)]


def pd_curve(predict, X, j, grid):
    out = []
    for v in grid:
        Z = X.copy()
        Z[:, j] = v
        out.append(float(predict(Z).mean()))
    return np.array(out)


def interpretability_a2(seeds=(0, 1, 2, 3, 4), n: int = 5000) -> dict:
    """Data of the chapter's correlated experiment (x2 = x1 + 0.1 noise, y = x1 + x3 + noise). Gradient boosting on
    (x1, x2, x3), half the data to train, PD and ALE of x1 and x2 on the other half at the 19 inner ALE edges. Per seed:
    least-squares slope of each curve and RMS distance of the centred curve to the centred truth (slope 1 for x1, 0 for
    x2); also the share of PD evaluation points with |x1 - x2| > 0.5 at the top grid value."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x1 = rng.standard_normal(n)
        x2 = x1 + 0.1 * rng.standard_normal(n)
        x3 = rng.standard_normal(n)
        yv = x1 + x3 + 0.5 * rng.standard_normal(n)
        X = np.c_[x1, x2, x3]
        half = n // 2
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=seed).fit(X[:half], yv[:half])
        Xt = X[half:]
        r = {"r2": float(m.score(Xt, yv[half:]))}
        for j in (0, 1):
            e, ale = ale_curve(m.predict, Xt, j)
            g, a = e[1:-1], ale[1:-1]
            pdv = pd_curve(m.predict, Xt, j, g)
            truth = g if j == 0 else 0 * g
            c = lambda v: v - v.mean()
            r[j] = {"pd_slope": float(np.polyfit(g, pdv, 1)[0]), "ale_slope": float(np.polyfit(g, a, 1)[0]),
                    "pd_rms": float(np.sqrt(np.mean((c(pdv) - c(truth)) ** 2))),
                    "ale_rms": float(np.sqrt(np.mean((c(a) - c(truth)) ** 2)))}
            if j == 0:
                r["off_top"] = float((np.abs(g[-1] - Xt[:, 1]) > 0.5).mean())
        rows.append(r)
    mean = lambda f: float(np.mean([f(r) for r in rows]))
    return {"rows": rows, "pd1": mean(lambda r: r[0]["pd_slope"]), "ale1": mean(lambda r: r[0]["ale_slope"]),
            "pd2": mean(lambda r: r[1]["pd_slope"]), "ale2": mean(lambda r: r[1]["ale_slope"]),
            "pd1_rms": mean(lambda r: r[0]["pd_rms"]), "ale1_rms": mean(lambda r: r[0]["ale_rms"]),
            "ale_sum": mean(lambda r: r[0]["ale_slope"] + r[1]["ale_slope"]),
            "pd_below_ale": sum(r[0]["pd_slope"] < r[0]["ale_slope"] for r in rows),
            "off_top": mean(lambda r: r["off_top"]), "r2": mean(lambda r: r["r2"])}


def interpretability_a3(alpha: float = 0.2, window: int = 28, seed: int = 0) -> dict:
    """CQR on P02 for the 80% quantile-boosting interval of tab:time-series:intervals. The two quantile models are refitted
    on the days before the calibration window (so calibration scores are out of sample); scores max(lo - y, y - hi) of
    all 32 series. (a) fixed window: the 28 days just before the test period; (b) rolling: for each test day the 28
    days just before it, updated daily with the actual sales. Coverage overall and on the 4 slow series, mean width."""
    from aiguide import timeseries as ts
    from aiguide.datasets import p02_demand
    d = p02_demand()
    y, (S, T) = d["sales"].astype(float), d["sales"].shape
    F_ = ts._features(d)
    o, start, H = T - ts.HORIZON, 120, ts.HORIZON
    c0 = o - window
    Xtr, ytr = F_[:, start:c0].reshape(-1, F_.shape[2]), y[:, start:c0].reshape(-1)
    Xall = F_[:, c0:].reshape(-1, F_.shape[2])
    lo = ts._gbm(Xtr, ytr, loss="quantile", quantile=alpha / 2, seed=seed).predict(Xall).reshape(S, -1)
    hi = ts._gbm(Xtr, ytr, loss="quantile", quantile=1 - alpha / 2, seed=seed).predict(Xall).reshape(S, -1)
    yy = y[:, c0:]
    score = np.maximum(lo - yy, yy - hi)                     # (S, window + H)
    slow = d["item"] == d["item"].max()
    test = slice(window, window + H)

    def summary(L, U):
        inside = (yy[:, test] >= L) & (yy[:, test] <= U)
        return {"coverage": float(inside.mean()), "coverage_slow": float(inside[slow].mean()),
                "coverage_rest": float(inside[~slow].mean()), "width": float((U - L).mean())}
    out = {"raw": summary(lo[:, test], hi[:, test])}
    q = float(interpret.conformal_quantile(score[:, :window].ravel(), alpha))
    out["fixed"] = summary(lo[:, test] - q, hi[:, test] + q)
    out["fixed"]["q"] = q
    qs = np.array([interpret.conformal_quantile(score[:, t - window:t].ravel(), alpha) for t in range(window, window + H)])
    out["rolling"] = summary(lo[:, test] - qs, hi[:, test] + qs)
    out["rolling"].update({"q_min": float(qs.min()), "q_max": float(qs.max())})
    out["n_scores"] = int(S * window)
    out["cal_coverage"] = float((score[:, :window] <= q).mean())
    out["atom_share"] = float((score[:, :window] == q).mean())          # scores tied at q (lower bound above 0)
    out["slow_lo"] = float(lo[slow].min())
    out["slow_cal_coverage"] = float(((score[:, :window] <= q)[slow]).mean())
    out["rest_cal_coverage"] = float(((score[:, :window] <= q)[~slow]).mean())
    return out


# ---------------------------------------------- Fairness [A]
def fairness_ethics_a1(thresholds=(0.8, 0.85, 0.9, 0.95)) -> dict:
    """The audit numbers are PPV of the optimal decision (true p >= 0.8) measured with recorded labels. Raising group B's
    threshold t on the true probability: B's approval rate, true PPV, and expected recorded PPV 0.85 E[p | p >= t]
    (15% of B's repaid loans are recorded as defaults, so recorded PPV can never exceed 0.85); expected profit per
    B applicant."""
    te = fair.splits()["test"]
    B, A = te["g"] == 1, te["g"] == 0
    apA = A & (te["p"] >= fair.BAYES_THRESHOLD)
    rows = {}
    for t in thresholds:
        ap = B & (te["p"] >= t)
        rows[t] = {"rate": float(ap.sum() / B.sum()), "true_ppv": float(te["y"][ap].mean()),
                   "recorded_ppv": float(te["recorded"][ap].mean()), "expected_recorded": 0.85 * float(te["p"][ap].mean()),
                   "profit_b": fair.expected_profit(te["p"][B], (te["p"] >= t)[B])}
    return {"rows": rows, "ppv_a": float(te["y"][apA].mean()), "ppv_a_recorded": float(te["recorded"][apA].mean()),
            "ceiling": 0.85, "base_true_b": float(te["y"][B].mean()), "base_recorded_b": float(te["recorded"][B].mean())}


def _roc_hull(score, label, n_thr: int = 400):
    """Upper concave hull of the ROC points (FPR, TPR) of the rules 'approve if score >= thr'. Returns arrays of
    hull FPR, TPR and the threshold of each vertex (inf = approve nobody, -inf = approve everybody)."""
    thr = np.r_[np.inf, np.unique(np.quantile(score, np.linspace(0, 1, n_thr)))[::-1], -np.inf]
    pos, neg = label == 1, label == 0
    pts = sorted({(float((score[neg] >= t).mean()), float((score[pos] >= t).mean()), float(t)) for t in thr})
    hull = []
    for p in pts:                                       # monotone chain, upper hull
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                  - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) >= 0:
            hull.pop()
        hull.append(p)
    h = np.array(hull)
    return h[:, 0], h[:, 1], h[:, 2]


def _mix_at(f, hf, ht, hth):
    """Two thresholds and the probability of the lower one that reach FPR f on the hull segment containing f."""
    i = int(np.clip(np.searchsorted(hf, f, side="right") - 1, 0, len(hf) - 2))
    lam = 0.0 if hf[i + 1] == hf[i] else (f - hf[i]) / (hf[i + 1] - hf[i])
    return hth[i], hth[i + 1], float(lam), float(ht[i] + lam * (ht[i + 1] - ht[i]))


def equalized_odds_rule(score, label, g, grid: int = 2001):
    """Hardt et al. post-processing: pick the common (FPR, TPR) in both groups' ROC hulls that maximises profit
    (GAIN per approved repayer, LOSS per approved defaulter) measured with `label`. For each group returns
    (reject-all probability, high threshold, low threshold, probability of the low threshold)."""
    hulls = {k: _roc_hull(score[g == k], label[g == k]) for k in (0, 1)}
    fs = np.linspace(0, 1, grid)
    tpr = np.minimum(*[np.interp(fs, hulls[k][0], hulls[k][1]) for k in (0, 1)])
    w = {k: (g == k).mean() for k in (0, 1)}
    base = {k: label[g == k].mean() for k in (0, 1)}
    profit = sum(w[k] * (base[k] * tpr * fair.GAIN - (1 - base[k]) * fs * fair.LOSS) for k in (0, 1))
    i = int(np.argmax(profit))
    f, t = float(fs[i]), float(tpr[i])
    rules = {}
    for k in (0, 1):
        hf, ht, hth = hulls[k]
        if np.interp(f, hf, ht) <= t + 1e-12:              # binding group: two thresholds on its hull
            a, b, lam, _ = _mix_at(f, hf, ht, hth)
            rules[k] = (0.0, a, b, lam)
        else:                                              # dominant group: hull point on the ray through (f, t), then
            lo_, hi_ = f, 1.0                              # reject everyone with the remaining probability
            for _ in range(60):
                mid = (lo_ + hi_) / 2
                if np.interp(mid, hf, ht) > t / f * mid:
                    lo_ = mid
                else:
                    hi_ = mid
            a, b, lam, _ = _mix_at(lo_, hf, ht, hth)
            rules[k] = (1 - f / lo_, a, b, lam)
    return {"fpr": f, "tpr": t, "profit": float(profit[i]), "rules": rules}


def apply_eo(score, g, rules, seed: int = 0):
    rng = np.random.default_rng(seed)
    u, v = rng.random(len(score)), rng.random(len(score))
    out = np.zeros(len(score), bool)
    for k, (reject, high, low, lam) in rules.items():
        m = g == k
        thr = np.where(v[m] < lam, low, high)
        out[m] = (u[m] >= reject) & (score[m] >= thr)
    return out


def fairness_ethics_a2(seed: int = 0) -> dict:
    """Equalized odds by randomised thresholds on the chapter's base model (recorded labels, no group column), chosen on
    the validation set with recorded labels (realistic) and with true labels (oracle). Judged on the test set with true
    labels, next to the equal-opportunity thresholds of tab:fairness-ethics:mitigation."""
    s = fair.splits()
    tr, va, te = s["train"], s["valid"], s["test"]
    f = fair.fit(tr, "recorded")
    sv, st = f(va), f(te)
    out = {}
    for name, lab in (("recorded", va["recorded"]), ("true", va["y"])):
        rule = equalized_odds_rule(sv, lab, va["g"])
        ap = apply_eo(st, te["g"], rule["rules"], seed)
        out[name] = {"target": (rule["fpr"], rule["tpr"]), "rules": rule["rules"], **fair.summarize(te, ap)}
        out[name]["fpr_true"] = {k: float(ap[(te["g"] == k) & (te["y"] == 0)].mean()) for k in (0, 1)}
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    _, thr = fair._search(sv, va, va["recorded"], "opportunity", grid)
    ap = fair.apply_thresholds(st, te["g"], thr)
    out["opportunity"] = fair.summarize(te, ap)
    out["opportunity"]["fpr_true"] = {k: float(ap[(te["g"] == k) & (te["y"] == 0)].mean()) for k in (0, 1)}
    return out


def fairness_ethics_a3(flips=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)) -> dict:
    """Group B's approval rate and true TPR at threshold 0.8 for the base model (recorded labels), reweighing and the
    model trained on true labels, as the share of B's repaid loans recorded as defaults varies. The optimal decision
    (true p >= 0.8) does not depend on flip."""
    rows = {}
    for fl in flips:
        s = fair.splits(flip=fl)
        tr, te = s["train"], s["test"]
        B = te["g"] == 1
        models = {"unaware": fair.fit(tr, "recorded"),
                  "reweighed": fair.fit(tr, "recorded", weights=fair.reweigh(tr["recorded"], tr["g"])),
                  "true_label": fair.fit(tr, "y")}
        rows[fl] = {}
        for name, m in models.items():
            ap = m(te) >= fair.BAYES_THRESHOLD
            rows[fl][name] = {"rate_b": float(ap[B].mean()), "tpr_b": float(ap[B & (te["y"] == 1)].mean()),
                              "rate_a": float(ap[~B].mean())}
        rows[fl]["w_b1"] = float(fair.reweigh(tr["recorded"], tr["g"])[(tr["g"] == 1) & (tr["recorded"] == 1)][0])
    te = fair.splits()["test"]
    B = te["g"] == 1
    opt = te["p"] >= fair.BAYES_THRESHOLD
    best = min(flips, key=lambda fl: abs(rows[fl]["reweighed"]["rate_b"] - float(opt[B].mean())))
    return {"rows": rows, "optimal_rate_b": float(opt[B].mean()), "optimal_tpr_b": float(opt[B & (te["y"] == 1)].mean()),
            "closest_flip": best}


# ---------------------------------------------- AI security [A]
def adversarial_train(X, y, eps: float = 0.02, seed: int = 0, epochs: int = 15, lr: float = 3e-3, batch: int = 64):
    """SmallCNN trained on a 50/50 mix of clean and FGSM images (Goodfellow et al.): every batch, FGSM examples of size
    eps are generated against the current model, and the loss is the mean of the clean and the adversarial loss."""
    import torch
    from aiguide import cnn
    torch.manual_seed(seed)
    net = cnn.SmallCNN(pool="max")
    model = sec._Standardized(net)
    Xr, yt = torch.as_tensor(X).unsqueeze(1), torch.as_tensor(y)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xr), generator=gen)
        for s in range(0, len(Xr), batch):
            idx = perm[s:s + batch]
            xa = sec.fgsm(model, Xr[idx], yt[idx], eps)
            opt.zero_grad()                                   # fgsm's backward also filled parameter gradients
            ce = torch.nn.functional.cross_entropy
            loss = 0.5 * ce(model(Xr[idx]), yt[idx]) + 0.5 * ce(model(xa), yt[idx])
            loss.backward()
            opt.step()
    net.eval()
    return model


def robustness_table(model, Xt, yt, eps_list=(0.0, 0.005, 0.01, 0.02, 0.04)) -> dict:
    import torch
    x, t = torch.as_tensor(Xt).unsqueeze(1), torch.as_tensor(yt)
    acc = lambda z: float((model(z).argmax(1) == t).float().mean())
    return {e: {"fgsm": acc(sec.fgsm(model, x, t, e)), "pgd": acc(sec.pgd(model, x, t, e))} for e in eps_list}


def ai_security_a1(seed: int = 0) -> dict:
    """Accuracy under FGSM and PGD of the chapter's defect classifier and of the adversarially trained one."""
    X, y, Xt, yt = sec._surfaces()
    return {"standard": robustness_table(sec.defect_model(X, y, seed), Xt, yt),
            "adversarial": robustness_table(adversarial_train(X, y, 0.02, seed), Xt, yt)}


def _cam_argmax(net, X, target):
    """Pixel position of the Grad-CAM maximum (map up-sampled bilinearly to the image size) for class `target`."""
    import torch
    from aiguide import cnn
    cam = cnn.grad_cam(net, cnn.standardize(X), target)
    up = torch.nn.functional.interpolate(cam.unsqueeze(1), size=X.shape[1:], mode="bilinear", align_corners=False)[:, 0]
    flat = up.reshape(len(X), -1).argmax(1).numpy()
    return flat // X.shape[2], flat % X.shape[2]


def ai_security_a2(k: int = 20, seed: int = 0) -> dict:
    """The poisoned model of ex:ai-security:backdoor (k = 20, same picks as the chapter's loop) and the clean model.
    Share of Grad-CAM maxima in the 8 x 8 top-left corner (where the 3 x 3 stamp sits) on stamped defective test images,
    for the predicted class 'good' (0) and for 'defect' (1), and on unstamped defective images; share of maxima on the
    (dilated) defect mask for unstamped defective images."""
    import torch
    from aiguide import cnn
    from aiguide.datasets import p03_surfaces
    X, y, Xt, yt = sec._surfaces()
    _, _, Mt, _ = p03_surfaces(n=1000, seed=2028, contrast=0.3)
    defects = np.flatnonzero(y == 1)
    rng = np.random.default_rng(seed)
    for kk in (0, 10, k):                                   # reproduce the chapter's sequence of picks
        pick = rng.choice(defects, kk, replace=False)
    models = {"poisoned": sec.defect_model(np.concatenate([X, sec.stamp(X[pick])]),
                                           np.concatenate([y, np.zeros(k, y.dtype)]), seed),
              "clean": sec.defect_model(X, y, seed)}
    d = yt == 1
    S, C = sec.stamp(Xt[d]), Xt[d]
    corner = lambda rc: float(((rc[0] < 8) & (rc[1] < 8)).mean())
    out = {}
    for name, m in models.items():
        with torch.no_grad():
            fooled = m(torch.as_tensor(S).unsqueeze(1)).argmax(1).numpy() == 0
        r0, r1 = _cam_argmax(m.net, S, 0), _cam_argmax(m.net, S, 1)
        out[name] = {"attack": float(fooled.mean()), "corner_good": corner(r0), "corner_defect": corner(r1),
                     "corner_good_fooled": corner((r0[0][fooled], r0[1][fooled])) if fooled.any() else 0.0,
                     "corner_clean_defect": corner(_cam_argmax(m.net, C, 1)),
                     "on_defect_clean": cnn.cam_hits(m.net, C, Mt[d])[0]}
        flips = {}                                          # trigger search: a bright 3 x 3 patch at each grid position
        for r in range(1, 29, 3):
            for c in range(1, 29, 3):
                P = C.copy()
                P[:, r:r + 3, c:c + 3] = 1.0
                with torch.no_grad():
                    flips[(r, c)] = float((m(torch.as_tensor(P).unsqueeze(1)).argmax(1) == 0).float().mean())
        ranked = sorted(flips, key=flips.get, reverse=True)
        out[name].update({"positions": len(flips), "best_pos": ranked[0], "best_flip": flips[ranked[0]],
                          "second_flip": flips[ranked[1]]})
    return out


def ai_security_a3(sizes=(50, 100, 150, 200, 300), seeds=range(10), keys: int = 20, per_key: int = 100,
                   target: float = 0.94) -> dict:
    """Agreement of the decision-only surrogate (the chapter's extraction_experiment) by number of queries, over seeds;
    smallest size whose median agreement reaches the target, and how long the attacker needs with `keys` keys."""
    agree = {n: [sec.extraction_experiment(seed=s, sizes=(n,))[n] for s in seeds] for n in sizes}
    med = {n: float(np.median(v)) for n, v in agree.items()}
    need = next(n for n in sizes if med[n] >= target)
    return {"median": med, "min": {n: float(np.min(v)) for n, v in agree.items()}, "need": need,
            "daily": keys * per_key, "hours": 24 * need / (keys * per_key), "one_key_days": need / per_key}


# ---------------------------------------------- Privacy [A]
def _classes(rows, tw, sw):
    from collections import defaultdict
    c = defaultdict(list)
    for r in rows:
        c[(r["region"], r["plan"], (r["tenure_months"] - 1) // tw, int(r["monthly_spend"] // sw))].append(r["churn"])
    return c


def privacy_a1(tenure_widths=(12, 24, 36, 48, 60, 72), spend_widths=(100, 200, 300, 500, 700, 1300),
               seed: int = 0) -> dict:
    """Generalisations of P01 (region and plan kept; tenure in bands of tw months, spend in bands of sw thousand dong;
    1300 = one band for all). For each, smallest class and whether every class has k >= 5 and both churn labels
    (distinct 2-diversity). Test AUC of the chapter's logistic model when tenure and spend are replaced by their band
    midpoints, for the full table and for the Pareto-minimal valid generalisations."""
    from aiguide import framing as F
    rows = privacy._p01_rows()
    X, y, _ = F.p01_arrays()
    tr, te = F.split(len(y), seed)
    spend = np.array([r["monthly_spend"] for r in rows])
    grid = {}
    for tw in tenure_widths:
        for sw in spend_widths:
            c = _classes(rows, tw, sw)
            ok = all(len(v) >= 5 and len(set(v)) == 2 for v in c.values())
            grid[(tw, sw)] = {"classes": len(c), "k": min(len(v) for v in c.values()), "valid": ok,
                              "bad_share": sum(len(v) for v in c.values() if len(v) < 5 or len(set(v)) < 2) / len(rows)}
    valid = [key for key, v in grid.items() if v["valid"]]
    pareto = sorted(key for key in valid if not any(o != key and o[0] <= key[0] and o[1] <= key[1] for o in valid))

    def auc_for(tw, sw):
        V = X.copy()
        V[:, 1] = (V[:, 1] - 1) // tw * tw + (tw + 1) / 2
        V[:, 0] = np.log((spend // sw) * sw + sw / 2)
        return privacy.auc(y[te], F.fit_lr(V[tr], y[tr]).predict_proba(V[te])[:, 1])
    return {"grid": grid, "pareto": pareto, "auc_full": privacy.auc(y[te], F.fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]),
            "auc": {key: auc_for(*key) for key in pareto}}


def dp_auc_bound(eps: float, delta: float, grid: int = 200001) -> float:
    """Largest AUC of any membership test against an (eps, delta)-DP mechanism: its ROC satisfies
    TPR <= e^eps FPR + delta and TPR <= 1 - e^-eps (1 - delta - FPR)."""
    f = np.linspace(0, 1, grid)
    t = np.clip(np.minimum(np.exp(eps) * f + delta, 1 - np.exp(-eps) * (1 - delta - f)), 0, 1)
    return float(np.trapezoid(t, f))


def privacy_a2(n: int = 1000, epsilons=(math.inf, 8.0, 1.0), steps: int = 200, lr: float = 8.0, delta: float = 1e-5,
               noise_seeds: int = 5, seed: int = 0) -> dict:
    """The membership attack of ex:ai-security:extract (score = model probability of the true label) against logistic
    regression trained by the chapter's DP gradient descent on n members (P01, public scaling), n non-members held out.
    Attack AUC and test AUC averaged over noise seeds, next to the DP bound on the attack AUC."""
    from sklearn.metrics import roc_auc_score
    X, yv = privacy.scaled_features()
    idx = np.random.default_rng(seed).permutation(len(yv))
    mem, non = idx[:n], idx[n:2 * n]
    truth = np.r_[np.ones(n), np.zeros(n)]
    out = {}
    for eps in epsilons:
        sig = 0.0 if math.isinf(eps) else privacy.sigma_for_epsilon(steps, eps, delta)
        att, acc = [], []
        for k in range(noise_seeds):
            w = privacy.dp_gd(X[mem], yv[mem], steps, sig, lr=lr, seed=k)
            p = 1 / (1 + np.exp(-X @ w))
            conf = np.where(yv == 1, p, 1 - p)
            att.append(roc_auc_score(truth, np.r_[conf[mem], conf[non]]))
            acc.append(privacy.auc(yv[non], X[non] @ w))
        out[eps] = {"sigma": sig, "attack_auc": float(np.mean(att)), "attack_max": float(np.max(att)),
                    "test_auc": float(np.mean(acc)),
                    "bound": 1.0 if math.isinf(eps) else dp_auc_bound(eps, delta)}
    return out


def privacy_a3(target: int = 1234, eps: float = 0.1, clip: float = 1300.0, seed: int = 0) -> dict:
    """Training-set mean and standard deviation of monthly spend published with the model (n = 3500 training
    customers). An attacker who knows the other n - 1 spends recovers the target's exactly from the mean, and again from
    the standard deviation and the mean (sum of squares). With a DP mean (Laplace on the sum clipped to [0, clip],
    epsilon eps, n public) the same attack is off by the noise."""
    from aiguide import framing as F
    rows = privacy._p01_rows()
    spend = np.array([r["monthly_spend"] for r in rows])
    tr, _ = F.split(len(spend), seed)
    x = spend[tr]
    n = len(x)
    mu, sd = x.mean(), x.std()
    i = target % n
    others = np.delete(x, i)
    from_mean = n * mu - others.sum()
    from_sd = math.sqrt(n * (sd ** 2 + mu ** 2) - (others ** 2).sum())
    b = clip / eps
    rng = np.random.default_rng(seed)
    dp_mu = (np.clip(x, 0, clip).sum() + rng.laplace(0, b)) / n
    return {"n": n, "true": float(x[i]), "mean": float(mu), "sd": float(sd), "err_mean": float(abs(from_mean - x[i])),
            "err_sd": float(abs(from_sd - x[i])), "dp_scale": b, "dp_attack_sd": math.sqrt(2) * b,
            "dp_mean": float(dp_mu), "dp_mean_sd": math.sqrt(2) * b / n, "max_spend": float(spend.max())}


# ---------------------------------------------- Governance [A]
def add_months(day: str, months: int) -> str:
    """'DD/MM/YYYY' plus a whole number of months (the day of month is kept)."""
    dd, mm, yy = (int(v) for v in day.split("/"))
    k = (mm - 1) + months
    return f"{dd:02d}/{k % 12 + 1:02d}/{yy + k // 12}"


def governance_a1() -> dict:
    """Transition deadlines of Article 35 for systems already in operation when the law took effect on 01/03/2026."""
    return {"finance": add_months("01/03/2026", 18), "other": add_months("01/03/2026", 12)}


def governance_a2(draws: int = 10000, seed: int = 0) -> dict:
    """Each probability and impact of the chapter's register drawn in [x/2, 2x], log-uniformly (symmetric on the
    ratio scale) and uniformly. Share of draws in which each risk has the largest expected loss, and for each risk the
    share of draws in which it keeps its baseline rank."""
    names = [r[0] for r in gov.REGISTER]
    p0 = np.array([r[1] for r in gov.REGISTER])
    i0 = np.array([r[2] for r in gov.REGISTER])
    base_rank = np.argsort(np.argsort(-p0 * i0))
    out = {}
    for kind in ("log", "uniform"):
        rng = np.random.default_rng(seed)
        if kind == "log":
            fp, fi = 2.0 ** rng.uniform(-1, 1, (draws, len(names))), 2.0 ** rng.uniform(-1, 1, (draws, len(names)))
        else:
            fp, fi = rng.uniform(0.5, 2, (draws, len(names))), rng.uniform(0.5, 2, (draws, len(names)))
        loss = p0 * fp * i0 * fi
        ranks = np.argsort(np.argsort(-loss, axis=1), axis=1)
        top = np.bincount(loss.argmax(1), minlength=len(names)) / draws
        out[kind] = {"top": dict(zip(names, top.tolist())),
                     "keep": dict(zip(names, (ranks == base_rank).mean(0).tolist())),
                     "rank_range": {nm: (int(np.percentile(ranks[:, j], 5)) + 1, int(np.percentile(ranks[:, j], 95)) + 1)
                                    for j, nm in enumerate(names)}}
    out["names"] = names
    return out


def governance_a3(boot: int = 2000, seed: int = 0) -> dict:
    """The P01 model card: AUC on the 1500 test customers and its bootstrap standard deviation, to show that a 0.02 error
    is within about one or two standard errors and cannot be spotted by plausibility, only by regeneration."""
    from sklearn.metrics import roc_auc_score
    from aiguide import framing as F
    X, y, _ = F.p01_arrays()
    tr, te = F.split(len(y), 0)
    s = F.fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(boot):
        b = rng.integers(0, len(te), len(te))
        aucs.append(roc_auc_score(y[te][b], s[b]))
    sd = float(np.std(aucs, ddof=1))
    return {"auc": gov.p01_card()["all"]["auc"], "sd": sd, "z": 0.02 / sd}
