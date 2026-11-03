"""Evaluating generative AI applications (chapter: Evaluating Generative AI Applications).

No large model runs offline, and the chapter is about the statistics of evaluation rather than about one model, so
every experiment simulates a system, a judge or a set of raters whose true behavior is known: per-question success
probabilities, a judge's sensitivity and specificity, raters' accuracy, a judge's position bias. Each evaluation
method is then checked against that known truth: does its interval cover the true value, does its gate raise false
alarms, does its metric rank systems in the true order. Requires numpy only.
"""
import math

import numpy as np

from aiguide.prompting import mcnemar_exact


# ---------------------------------------------- listings
def clustered_se(scores, clusters):
    """Standard error of the mean score when questions come in
    clusters (several questions about one document)."""
    s, g = np.asarray(scores, float), np.asarray(clusters)
    n, resid = len(s), s - s.mean()
    sums = np.array([resid[g == c].sum() for c in np.unique(g)])
    return math.sqrt((sums ** 2).sum()) / n


def token_f1(pred, ref):
    """Token-overlap F1 between a predicted and a reference
    answer (bags of tokens, as in extractive QA scoring)."""
    common = sum(min(pred.count(t), ref.count(t)) for t in set(pred))
    if common == 0:
        return 0.0
    p, r = common / len(pred), common / len(ref)
    return 2 * p * r / (p + r)


def corrected_rate(p_obs, sens, spec):
    """True rate from the rate a judge reports, given the judge's
    sensitivity and specificity (clipped to [0, 1])."""
    est = (p_obs + spec - 1) / (sens + spec - 1)
    return min(1.0, max(0.0, est))


def cohen_kappa(table):
    """Chance-corrected agreement of two raters from a k x k
    table of counts (rows: rater 1, columns: rater 2)."""
    t = np.asarray(table, float) / np.sum(table)
    p_o = np.trace(t)
    p_e = float(t.sum(axis=1) @ t.sum(axis=0))
    return (p_o - p_e) / (1 - p_e)


def regression_gate(old_right, new_right, alpha=0.05):
    """CI gate on paired results: block the new version only if
    it loses significantly more questions than it wins."""
    old, new = np.asarray(old_right), np.asarray(new_right)
    b = int(np.sum(old & ~new))           # only old right
    c = int(np.sum(~old & new))           # only new right
    return b > c and mcnemar_exact(b, c) / 2 < alpha


# ---------------------------------------------- 1. two sources of variance
def beta_params(mean: float, var: float) -> tuple[float, float]:
    """Beta(a, b) with the given mean and variance."""
    k = mean * (1 - mean) / var - 1
    return mean * k, (1 - mean) * k


def accuracy_se(var_p: float, mean: float, n: int, r: int) -> float:
    """SE of mean accuracy over n questions and r generations each: Var(p)/n + E[p(1-p)]/(n r) (total variance)."""
    within = mean * (1 - mean) - var_p
    return math.sqrt(var_p / n + within / (n * r))


def simulate_accuracy(mean: float, var_p: float, n: int, r: int, reps: int = 4000, seed: int = 0) -> np.ndarray:
    """Measured accuracy of a system whose question difficulties p_i ~ Beta are redrawn with the question set."""
    rng = np.random.default_rng(seed)
    a, b = beta_params(mean, var_p)
    p = rng.beta(a, b, size=(reps, n))
    return rng.binomial(r, p).sum(axis=1) / (n * r)


def rerun_difference(mean: float, var_p: float, n: int, reps: int = 4000, seed: int = 1) -> np.ndarray:
    """Accuracy difference between two runs of the SAME system on the SAME n questions (sampling noise only)."""
    rng = np.random.default_rng(seed)
    a, b = beta_params(mean, var_p)
    p = rng.beta(a, b, size=(reps, n))
    return (rng.random((reps, n)) < p).mean(axis=1) - (rng.random((reps, n)) < p).mean(axis=1)


# ---------------------------------------------- 2. building the evaluation set
def items_for_halfwidth(acc: float, half: float, z: float = 1.96) -> int:
    """Questions needed for a normal-approximation interval acc +/- half."""
    return math.ceil(z * z * acc * (1 - acc) / half ** 2)


def clustered_experiment(n_docs: int = 50, per_doc: int = 8, mean: float = 0.7, icc_var: float = 0.04,
                         reps: int = 4000, seed: int = 0) -> dict:
    """Questions about the same document share a difficulty (document effect on the success probability). Coverage
    of nominal 95% intervals built with the naive SE (independent questions) and with the clustered SE."""
    rng = np.random.default_rng(seed)
    a, b = beta_params(mean, icc_var)
    g = np.repeat(np.arange(n_docs), per_doc)
    naive = clus = 0
    ratios = []
    for _ in range(reps):
        p_doc = rng.beta(a, b, n_docs)
        s = (rng.random(n_docs * per_doc) < p_doc[g]).astype(float)
        m = s.mean()
        se_n = s.std(ddof=1) / math.sqrt(len(s))
        se_c = clustered_se(s, g)
        naive += abs(m - mean) <= 1.96 * se_n
        clus += abs(m - mean) <= 1.96 * se_c
        ratios.append(se_c / se_n)
    rho = icc_var / (mean * (1 - mean))
    return {"naive": naive / reps, "clustered": clus / reps, "se_ratio": float(np.mean(ratios)),
            "rho": rho, "design_effect": 1 + (per_doc - 1) * rho}


# ---------------------------------------------- 3. automatic metrics
REF = ["gói", "A", "có", "giá", "120"]
PARAPHRASE = ["giá", "của", "gói", "A", "là", "120"]


def answer_value(tokens) -> str | None:
    """Task-specific checker: the number stated in the answer."""
    nums = [t for t in tokens if t.isdigit()]
    return nums[0] if nums else None


def metric_experiment(n: int = 1000, seed: int = 0) -> dict:
    """Two systems answer price questions. A is right 80% of the time and always paraphrases; B is right 70% of the
    time and copies the reference wording. Mean exact match, token F1 and value check (the true accuracy)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, acc, template in (("A", 0.8, "para"), ("B", 0.7, "copy")):
        em = f1 = ok = 0.0
        for _ in range(n):
            price = str(int(rng.integers(100, 1000)))
            ref = ["gói", "A", "có", "giá", price]
            right = rng.random() < acc
            shift = int(rng.integers(1, 900))                 # never 0 mod 900: always a different price
            said = price if right else str((int(price) - 100 + shift) % 900 + 100)
            pred = (["giá", "của", "gói", "A", "là", said] if template == "para" else ["gói", "A", "có", "giá", said])
            em += pred == ref
            f1 += token_f1(pred, ref)
            ok += answer_value(pred) == price
        out[name] = {"exact_match": em / n, "token_f1": f1 / n, "value_check": ok / n}
    return out


# ---------------------------------------------- 4. LLM as a judge
def judge_experiment(pi: float = 0.735, sens: float = 0.95, spec: float = 0.60, n_eval: int = 1000,
                     n_cal: int = 200, reps: int = 1000, boots: int = 500, seed: int = 0) -> dict:
    """A judge labels answers as faithful with known sensitivity and specificity. Each repetition draws an unlabeled
    evaluation set and a human-labeled calibration set. Compares the naive rate (with its binomial interval), the
    corrected rate with an interval that ignores calibration uncertainty, and the corrected rate with a bootstrap
    over both sets. Returns mean estimates and coverage of the true rate pi."""
    rng = np.random.default_rng(seed)
    res = {k: [] for k in ("naive", "corrected")}
    cover = {"naive": 0, "eval_only": 0, "bootstrap": 0}
    for _ in range(reps):
        truth = rng.random(n_eval) < pi
        says = np.where(truth, rng.random(n_eval) < sens, rng.random(n_eval) < 1 - spec)
        ct = rng.random(n_cal) < pi
        cs = np.where(ct, rng.random(n_cal) < sens, rng.random(n_cal) < 1 - spec)
        se_hat, sp_hat = cs[ct].mean(), 1 - cs[~ct].mean()
        p = says.mean()
        est = corrected_rate(p, se_hat, sp_hat)
        res["naive"].append(p)
        res["corrected"].append(est)
        w = 1.96 * math.sqrt(p * (1 - p) / n_eval)
        cover["naive"] += abs(p - pi) <= w
        cover["eval_only"] += abs(est - pi) <= w / (se_hat + sp_hat - 1)
        bi = rng.integers(0, n_eval, (boots, n_eval))
        bc = rng.integers(0, n_cal, (boots, n_cal))
        pb = says[bi].mean(axis=1)
        tb, sb = ct[bc], cs[bc]
        seb = (sb & tb).sum(1) / np.maximum(tb.sum(1), 1)
        spb = 1 - (sb & ~tb).sum(1) / np.maximum((~tb).sum(1), 1)
        eb = np.clip((pb + spb - 1) / (seb + spb - 1), 0, 1)
        lo, hi = np.percentile(eb, [2.5, 97.5])
        cover["bootstrap"] += lo <= pi <= hi
    return {"naive_mean": float(np.mean(res["naive"])), "corrected_mean": float(np.mean(res["corrected"])),
            "observed_expected": sens * pi + (1 - spec) * (1 - pi),
            "coverage": {k: v / reps for k, v in cover.items()}}


def position_bias(t: float, q: float, n: int = 2000, seed: int = 0) -> dict:
    """Pairwise judge: with probability q it picks whichever answer is shown first, otherwise it prefers system A
    with probability t (the true preference). Win rate of A when A is always first, always second, and averaged over
    both orders; share of pairs whose two verdicts disagree; the corrected rate (avg - q/2) / (1 - q) with q
    estimated from the disagreement share."""
    rng = np.random.default_rng(seed)
    pref = rng.random(n) < t                                # A truly better on this pair (judge's view)

    def verdict(a_first):
        lazy = rng.random(n) < q
        return np.where(lazy, a_first, pref)

    first, second = verdict(True), verdict(False)
    avg = (first.mean() + second.mean()) / 2
    q_hat = float((first != second).mean())                # expected value is exactly q
    return {"a_first": float(first.mean()), "a_second": float(second.mean()), "swapped": float(avg),
            "disagree": q_hat, "corrected": float((avg - q_hat / 2) / (1 - q_hat))}


# ---------------------------------------------- 5. human raters
def majority_accuracy(p: float, k: int = 3) -> float:
    """Accuracy of a majority vote of k independent raters, each right with probability p (k odd, binary labels)."""
    return sum(math.comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(k // 2 + 1, k + 1))


def rater_experiment(n: int = 2000, prevalence: float = 0.735, acc: float = 0.9, seed: int = 0) -> dict:
    """Two humans and one judge, each independently right with probability acc on binary 'faithful' labels.
    Observed agreement and kappa for human-human and judge-human; exact expected agreement is acc^2 + (1-acc)^2."""
    rng = np.random.default_rng(seed)
    truth = rng.random(n) < prevalence
    lab = [np.where(rng.random(n) < acc, truth, ~truth) for _ in range(3)]

    def table(x, y):
        return [[int(np.sum(x & y)), int(np.sum(x & ~y))], [int(np.sum(~x & y)), int(np.sum(~x & ~y))]]

    hh, jh = table(lab[0], lab[1]), table(lab[2], lab[0])
    agree = lambda t: (t[0][0] + t[1][1]) / n
    return {"hh_agree": agree(hh), "jh_agree": agree(jh), "hh_kappa": float(cohen_kappa(hh)),
            "jh_kappa": float(cohen_kappa(jh)), "expected_agree": acc ** 2 + (1 - acc) ** 2}


# ---------------------------------------------- 6. regression gates in CI
def gate_experiment(n: int, drop: float, mean: float = 0.8, var_p: float = 0.05, reps: int = 2000,
                    seed: int = 0) -> dict:
    """Old and new versions answer the same n questions; each answer is a fresh draw (non-deterministic outputs).
    The new version's success probability on every question is lowered by `drop` (0 = no regression). Share of
    runs blocked by a naive gate (new accuracy lower by more than 2 points) and by the McNemar gate."""
    rng = np.random.default_rng(seed)
    a, b = beta_params(mean, var_p)
    naive = mc = 0
    for _ in range(reps):
        p = rng.beta(a, b, n)
        old = rng.random(n) < p
        new = rng.random(n) < np.clip(p - drop, 0, 1)
        naive += old.mean() - new.mean() > 0.02
        mc += regression_gate(old, new)
    return {"naive": naive / reps, "mcnemar": mc / reps}


def gate_table(ns=(200, 500, 1000), drops=(0.0, 0.03, 0.05)) -> dict:
    return {(n, d): gate_experiment(n, d) for n in ns for d in drops}


# ---------------------------------------------- 7. reading public benchmarks
def winners_curse(k: int, n: int = 500, acc: float = 0.7, reps: int = 20000, seed: int = 0) -> dict:
    """k models with the SAME true accuracy are scored on one public benchmark of n questions (independent noise).
    Mean score of the leaderboard winner, and its mean score on a fresh benchmark of the same size."""
    rng = np.random.default_rng(seed)
    scores = rng.binomial(n, acc, size=(reps, k)) / n
    best = scores.max(axis=1)
    fresh = rng.binomial(n, acc, size=reps) / n
    return {"winner": float(best.mean()), "fresh": float(fresh.mean())}


GATE_DROPS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)


def gate_curve(ns=(200, 500, 1000), drops=GATE_DROPS) -> dict:
    """Share of runs blocked by the McNemar gate (per n) and by the naive gate at n = 200, for each true drop; the
    figure's coordinates, rounded to 3 decimals."""
    out = {n: [(d, round(gate_experiment(n, d)["mcnemar"], 3)) for d in drops] for n in ns}
    out["naive200"] = [(d, round(gate_experiment(200, d)["naive"], 3)) for d in drops]
    return out


def expected_max_normal(k: int) -> float:
    """E[max of k independent standard normals], by numerical integration of x k phi(x) Phi(x)^(k-1)."""
    x = np.linspace(-10, 10, 200001)
    phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return float(np.trapezoid(x * k * phi * Phi ** (k - 1), x))
