"""Model evaluation from scratch (chapter: Model evaluation, selection and calibration).

Pure standard library on purpose: every metric of the chapter is visible as plain Python. The
tests cross-check the important functions against scikit-learn when it is installed.
"""
import math
import random


# ---------------------------------------------------------------- regression metrics
def regression_metrics(y: list[float], pred: list[float]) -> dict[str, float]:
    """MAE, MSE, RMSE, MAPE (fraction, requires y != 0) and R^2."""
    n = len(y)
    err = [p - t for p, t in zip(pred, y)]
    mae = sum(abs(e) for e in err) / n
    mse = sum(e * e for e in err) / n
    mape = sum(abs(e) / abs(t) for e, t in zip(err, y)) / n
    mean_y = sum(y) / n
    sst = sum((t - mean_y) ** 2 for t in y)
    return {"mae": mae, "mse": mse, "rmse": math.sqrt(mse), "mape": mape, "r2": 1 - mse * n / sst}


# ---------------------------------------------------------------- classification metrics
def confusion(y: list[int], scores: list[float], t: float) -> dict[str, int]:
    """Confusion counts when predicting positive for score >= t."""
    c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for yi, s in zip(y, scores):
        pos = s >= t
        c[("tp" if yi else "fp") if pos else ("fn" if yi else "tn")] += 1
    return c


def precision_recall_f1(c: dict[str, int]) -> tuple[float, float, float]:
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def roc_auc(y: list[int], scores: list[float]) -> float:
    """Probability that a random positive scores higher than a random negative (ties count 1/2)."""
    pos = [s for s, yi in zip(scores, y) if yi]
    neg = [s for s, yi in zip(scores, y) if not yi]
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def roc_points(y: list[int], scores: list[float]) -> list[tuple[float, float]]:
    """(FPR, TPR) when the threshold is lowered past each distinct score, from (0, 0) to (1, 1)."""
    P, N = sum(y), len(y) - sum(y)
    pts = [(0.0, 0.0)]
    for t in sorted(set(scores), reverse=True):
        c = confusion(y, scores, t)
        pts.append((c["fp"] / N, c["tp"] / P))
    return pts


def pr_points(y: list[int], scores: list[float]) -> list[tuple[float, float]]:
    """(recall, precision) when the threshold is lowered past each distinct score."""
    pts = []
    for t in sorted(set(scores), reverse=True):
        c = confusion(y, scores, t)
        pts.append((c["tp"] / (c["tp"] + c["fn"]), c["tp"] / (c["tp"] + c["fp"])))
    return pts


def average_precision(y: list[int], scores: list[float]) -> float:
    """Mean of the precision at the rank of each positive (no interpolation, no ties)."""
    ranked = [yi for _, yi in sorted(zip(scores, y), key=lambda z: -z[0])]
    hits, total = 0, 0.0
    for k, yi in enumerate(ranked, start=1):
        if yi:
            hits += 1
            total += hits / k
    return total / hits


def expected_costs(y: list[int], scores: list[float], c_fp: float, c_fn: float):
    """Total cost FP*c_fp + FN*c_fn for each candidate threshold (each distinct score, plus +inf)."""
    rows = []
    for t in sorted(set(scores), reverse=True) + [-math.inf]:
        c = confusion(y, scores, t)
        rows.append((t, c["fp"], c["fn"], c["fp"] * c_fp + c["fn"] * c_fn))
    return rows


def bayes_threshold(c_fp: float, c_fn: float) -> float:
    """Act on a calibrated probability p when p * c_fn > (1 - p) * c_fp."""
    return c_fp / (c_fp + c_fn)


def prior_shift(p: float, train_rate: float, true_rate: float) -> float:
    """Correct a probability learned with positive rate train_rate to the population rate."""
    odds = p / (1 - p) * (true_rate / (1 - true_rate)) / (train_rate / (1 - train_rate))
    return odds / (1 + odds)


# ---------------------------------------------------------------- ranking metrics
def precision_at_k(rel: list[float], k: int) -> float:
    return sum(1 for r in rel[:k] if r > 0) / k


def mrr(rankings: list[list[float]]) -> float:
    """Mean reciprocal rank of the first relevant item (0 if none) over several queries."""
    total = 0.0
    for rel in rankings:
        total += next((1 / i for i, r in enumerate(rel, start=1) if r > 0), 0.0)
    return total / len(rankings)


def dcg(rel: list[float], k: int | None = None) -> float:
    """Discounted cumulative gain with linear gain rel_i and discount log2(i + 1)."""
    return sum(r / math.log2(i + 1) for i, r in enumerate(rel[:k], start=1))


def ndcg(rel: list[float], k: int | None = None) -> float:
    return dcg(rel, k) / dcg(sorted(rel, reverse=True), k)


# ---------------------------------------------------------------- cross-validation
def kfold(n: int, k: int, seed: int = 0) -> list[list[int]]:
    """Shuffle 0..n-1 and cut it into k folds of (almost) equal size."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return [idx[f::k] for f in range(k)]


def knn_predict(Xtr, ytr, Xte, k: int) -> list[int]:
    """Majority vote of the k nearest training points (squared Euclidean distance)."""
    out = []
    for x in Xte:
        d = sorted((sum((a - b) ** 2 for a, b in zip(x, xt)), yt) for xt, yt in zip(Xtr, ytr))
        votes = sum(yt for _, yt in d[:k])
        out.append(1 if 2 * votes > k else 0)
    return out


def cv_accuracy(X, y, idx: list[int], k_nn: int, n_folds: int = 5, seed: int = 0) -> float:
    """k-fold CV accuracy of k-NN using only the rows listed in idx."""
    correct = 0
    for fold in kfold(len(idx), n_folds, seed):
        test = set(fold)
        tr = [idx[i] for i in range(len(idx)) if i not in test]
        te = [idx[i] for i in fold]
        pred = knn_predict([X[i] for i in tr], [y[i] for i in tr], [X[i] for i in te], k_nn)
        correct += sum(p == y[i] for p, i in zip(pred, te))
    return correct / len(idx)


def select_k(X, y, idx, grid, seed: int = 0) -> tuple[int, float]:
    """Hyperparameter search: the k with the best CV accuracy and that accuracy."""
    scores = [(cv_accuracy(X, y, idx, k, seed=seed), -k) for k in grid]
    best, neg_k = max(scores)
    return -neg_k, best


def nested_cv(X, y, grid, outer: int = 5, seed: int = 0) -> float:
    """Outer folds only evaluate; the inner CV on the outer training part chooses k."""
    n, correct = len(y), 0
    for fold in kfold(n, outer, seed + 1):
        test = set(fold)
        tr = [i for i in range(n) if i not in test]
        k, _ = select_k(X, y, tr, grid, seed)
        pred = knn_predict([X[i] for i in tr], [y[i] for i in tr], [X[i] for i in fold], k)
        correct += sum(p == y[i] for p, i in zip(pred, fold))
    return correct / n


def noise_data(n: int = 100, d: int = 10, seed: int = 0):
    """Features and labels drawn independently: no model can beat 50% accuracy in expectation."""
    rng = random.Random(seed)
    X = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    y = [rng.randint(0, 1) for _ in range(n)]
    return X, y


# ---------------------------------------------------------------- calibration
def brier(y: list[int], p: list[float]) -> float:
    return sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(y)


def ece(y: list[int], p: list[float], n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins [0, 1/B), ..., [(B-1)/B, 1]."""
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for pi, yi in zip(p, y):
        bins[min(int(pi * n_bins), n_bins - 1)].append((pi, yi))
    total = 0.0
    for b in bins:
        if b:
            conf = sum(pi for pi, _ in b) / len(b)
            acc = sum(yi for _, yi in b) / len(b)
            total += len(b) / len(y) * abs(acc - conf)
    return total


def pav(y_sorted: list[float]) -> list[float]:
    """Pool adjacent violators: the non-decreasing fit closest to y in squared error."""
    blocks: list[list[float]] = []          # [sum, count]
    for v in y_sorted:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    return [s / c for s, c in blocks for _ in range(int(c))]


def isotonic_fit(scores: list[float], y: list[int]):
    """Return a step function score -> calibrated probability learned by PAV."""
    order = sorted(range(len(y)), key=lambda i: scores[i])
    xs = [scores[i] for i in order]
    fit = pav([float(y[i]) for i in order])

    def predict(s: float) -> float:
        j = max((i for i, x in enumerate(xs) if x <= s), default=0)
        return fit[j]
    return predict


def sigmoid(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def platt_fit(scores: list[float], y: list[int], steps: int = 50) -> tuple[float, float]:
    """Fit p = sigmoid(a * s + b) by Newton's method on the log loss."""
    a, b = 0.0, 0.0                         # p = 1/2 everywhere: the usual IRLS start
    for _ in range(steps):
        ga = gb = haa = hab = hbb = 0.0
        for s, yi in zip(scores, y):
            p = sigmoid(a * s + b)
            w = p * (1 - p)
            ga += (p - yi) * s
            gb += p - yi
            haa += w * s * s
            hab += w * s
            hbb += w
        det = haa * hbb - hab * hab
        a -= (hbb * ga - hab * gb) / det
        b -= (haa * gb - hab * ga) / det
    return a, b


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def overconfident_data(n: int, seed: int):
    """True P(y=1|x) = sigmoid(x); the model reports sigmoid(3x): right ranking, overconfident."""
    rng = random.Random(seed)
    xs = [rng.gauss(0, 1.5) for _ in range(n)]
    y = [1 if rng.random() < sigmoid(x) else 0 for x in xs]
    p_model = [sigmoid(3 * x) for x in xs]
    return p_model, y


# ---------------------------------------------------------------- comparing two models
def mcnemar(b: int, c: int) -> tuple[float, float]:
    """Chi-square statistic with continuity correction and its p-value (1 degree of freedom)."""
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return stat, math.erfc(math.sqrt(stat / 2))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value: under H0 the discordant outcomes are Binomial(b + c, 1/2)."""
    n, m = b + c, min(b, c)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_diff(b: int, c: int, n: int, reps: int = 10000, seed: int = 0):
    """95% percentile interval of acc(A) - acc(B) when resampling the n test cases.

    Only the discordant cases matter: +1 when A alone is right (b cases), -1 when B alone is.
    """
    rng = random.Random(seed)
    cases = [1] * b + [-1] * c + [0] * (n - b - c)
    diffs = sorted(sum(rng.choice(cases) for _ in range(n)) / n for _ in range(reps))
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]
