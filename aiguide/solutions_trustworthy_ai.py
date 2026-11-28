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
