"""Learning theory by experiment (chapter: The theoretical framework of machine learning).

Pure standard library. Every example uses a data distribution that we know exactly, so the true
risk is computed, not estimated: the gap between what a learner sees and the truth is then visible.
"""
import itertools
import math
import random

# ---------------------------------------------------------------- a known discrete distribution
# x takes three values; eta[x] = P(y = 1 | x).
P_X = {0: 0.5, 1: 0.3, 2: 0.2}
ETA = {0: 0.1, 1: 0.6, 2: 0.9}


def true_risk(h, p_x=P_X, eta=ETA) -> float:
    """0-1 risk of the classifier h: P(h(x) != y) under the known distribution."""
    return sum(p * (1 - eta[x] if h(x) == 1 else eta[x]) for x, p in p_x.items())


def bayes_risk(p_x=P_X, eta=ETA) -> float:
    """Risk of the Bayes classifier, which predicts 1 exactly when eta(x) > 1/2."""
    return sum(p * min(eta[x], 1 - eta[x]) for x, p in p_x.items())


def sample(n: int, rng: random.Random, p_x=P_X, eta=ETA) -> list[tuple[int, int]]:
    xs = rng.choices(list(p_x), weights=list(p_x.values()), k=n)
    return [(x, 1 if rng.random() < eta[x] else 0) for x in xs]


def empirical_risk(h, data) -> float:
    return sum(h(x) != y for x, y in data) / len(data)


def p_erm_wrong(n: int, p1: float = P_X[1], eta1: float = ETA[1]) -> float:
    """Exact probability that ERM over {h: 1[x>=1], h': 1[x>=2]} prefers the worse h'.

    The two rules differ only on x = 1. ERM prefers h' when, among the K examples with x = 1,
    label 0 is more frequent than label 1; a tie is broken by a fair coin.
    """
    total = 0.0
    for k in range(n + 1):
        pk = math.comb(n, k) * p1 ** k * (1 - p1) ** (n - k)
        wrong = 0.0
        for j in range(k + 1):                       # j = number of x = 1 examples with y = 1
            pj = math.comb(k, j) * eta1 ** j * (1 - eta1) ** (k - j)
            if k - j > j:
                wrong += pj
            elif k - j == j:
                wrong += 0.5 * pj
        total += pk * wrong
    return total


# ---------------------------------------------------------------- memorizing versus a threshold
def eta_step(x: float) -> float:
    """P(y = 1 | x) for x ~ U(0, 1): 0.1 on the left half, 0.9 on the right half."""
    return 0.1 if x < 0.5 else 0.9


def threshold_risk(t: float) -> float:
    """Exact 0-1 risk of h_t(x) = 1[x >= t] when x ~ U(0, 1) and P(y=1|x) = eta_step(x)."""
    t = min(max(t, 0.0), 1.0)
    left = 0.1 * min(t, 0.5) + 0.9 * max(t - 0.5, 0.0)            # predict 0 where x < t
    right = 0.9 * max(0.5 - t, 0.0) + 0.1 * (1 - max(t, 0.5))     # predict 1 where x >= t
    return left + right


def step_sample(n: int, seed: int) -> list[tuple[float, int]]:
    rng = random.Random(seed)
    xs = [rng.random() for _ in range(n)]
    return [(x, 1 if rng.random() < eta_step(x) else 0) for x in xs]


def erm_threshold(data) -> tuple[float, float]:
    """ERM over thresholds: try a cut between every pair of sorted inputs (and both ends)."""
    xs = sorted(x for x, _ in data)
    cands = [0.0] + [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [1.0 + 1e-9]
    best = min(cands, key=lambda t: (empirical_risk(lambda x: 1 if x >= t else 0, data), t))
    return best, empirical_risk(lambda x: 1 if x >= best else 0, data)


def memorizer(data):
    """Look up the training label of an input seen before; predict 0 for anything new."""
    table = dict(data)
    return lambda x: table.get(x, 0)


# ---------------------------------------------------------------- bias-variance by simulation
def poly_fit(xs: list[float], ys: list[float], degree: int) -> list[float]:
    """Least squares polynomial coefficients via QR (modified Gram-Schmidt), stable enough here."""
    A = [[x ** j for j in range(degree + 1)] for x in xs]
    m, p = len(A), degree + 1
    Q = [[A[i][j] for i in range(m)] for j in range(p)]             # columns
    R = [[0.0] * p for _ in range(p)]
    for j in range(p):
        for k in range(j):
            R[k][j] = sum(a * b for a, b in zip(Q[k], Q[j]))
            Q[j] = [a - R[k][j] * b for a, b in zip(Q[j], Q[k])]
        R[j][j] = math.sqrt(sum(a * a for a in Q[j]))
        Q[j] = [a / R[j][j] for a in Q[j]]
    qty = [sum(q * y for q, y in zip(Q[j], ys)) for j in range(p)]
    w = [0.0] * p
    for j in reversed(range(p)):
        w[j] = (qty[j] - sum(R[j][k] * w[k] for k in range(j + 1, p))) / R[j][j]
    return w


def poly_eval(w: list[float], x: float) -> float:
    return sum(c * x ** j for j, c in enumerate(w))


def f_true(x: float) -> float:
    return math.sin(math.pi * x)


def bias_variance(degree: int, n: int = 15, sigma: float = 0.3, reps: int = 500,
                  seed: int = 0) -> dict[str, float]:
    """Bias^2 and variance of a degree-`degree` polynomial fit, averaged over the n fixed inputs.

    Fixed design: x_i equally spaced in [-1, 1]; only the noise changes between the `reps` training
    sets, y_i = sin(pi x_i) + N(0, sigma^2). The expected squared error on a fresh label at the same
    inputs is then exactly noise + bias^2 + variance.
    """
    rng = random.Random(seed)
    xs = [-1 + 2 * i / (n - 1) for i in range(n)]
    preds = [[0.0] * reps for _ in xs]
    train_mse = 0.0
    for r in range(reps):
        ys = [f_true(x) + rng.gauss(0, sigma) for x in xs]
        w = poly_fit(xs, ys, degree)
        for i, x in enumerate(xs):
            preds[i][r] = poly_eval(w, x)
        train_mse += sum((preds[i][r] - y) ** 2 for i, y in enumerate(ys)) / n / reps
    bias2 = var = 0.0
    for i, x in enumerate(xs):
        mean = sum(preds[i]) / reps
        bias2 += (mean - f_true(x)) ** 2 / n
        var += sum((q - mean) ** 2 for q in preds[i]) / reps / n
    return {"bias2": bias2, "variance": var, "noise": sigma ** 2,
            "test_mse": sigma ** 2 + bias2 + var, "train_mse": train_mse}


# ---------------------------------------------------------------- PAC and VC
def finite_class_samples(h_size: int, eps: float, delta: float) -> int:
    """Smallest n with ln(2|H|/delta) / (2 eps^2) <= n (Hoeffding + union bound)."""
    return math.ceil(math.log(2 * h_size / delta) / (2 * eps ** 2))


def shatters(classifiers, points) -> bool:
    """True if the classifiers realise every one of the 2^m labelings of the points."""
    seen = {tuple(h(x) for x in points) for h in classifiers}
    return len(seen) == 2 ** len(points)


def thresholds(grid):
    return [lambda x, t=t: 1 if x >= t else 0 for t in grid]


def intervals(grid):
    return [lambda x, a=a, b=b: 1 if a <= x <= b else 0 for a in grid for b in grid if a <= b] + \
           [lambda x: 0]


# ---------------------------------------------------------------- No Free Lunch
def nfl_off_training_accuracy(learner, domain_size: int = 4, train_idx=(0, 1)) -> float:
    """Average accuracy on the points outside the training set, over ALL labelings of the domain."""
    test_idx = [i for i in range(domain_size) if i not in train_idx]
    total = 0.0
    labelings = list(itertools.product([0, 1], repeat=domain_size))
    for lab in labelings:
        train = [(i, lab[i]) for i in train_idx]
        h = learner(train)
        total += sum(h(i) == lab[i] for i in test_idx) / len(test_idx)
    return total / len(labelings)


def majority_learner(train):
    ones = sum(y for _, y in train)
    guess = 1 if 2 * ones > len(train) else 0
    return lambda i: guess


def nearest_learner(train):
    return lambda i: min(train, key=lambda t: (abs(t[0] - i), t[0]))[1]


# ---------------------------------------------------------------- leakage experiments
def corr(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    return sab / math.sqrt(saa * sbb)


def top_features(X, y, rows, k):
    """Indices of the k features most correlated (in absolute value) with y on the given rows."""
    cols = len(X[0])
    yy = [y[i] for i in rows]
    score = [abs(corr([X[i][j] for i in rows], yy)) for j in range(cols)]
    return sorted(range(cols), key=lambda j: -score[j])[:k]


def centroid_predict(X, y, train, test, feats):
    """Nearest class centroid using only the selected features."""
    cent = {}
    for c in (0, 1):
        rows = [i for i in train if y[i] == c]
        cent[c] = [sum(X[i][j] for i in rows) / len(rows) for j in feats]
    out = []
    for i in test:
        d = {c: sum((X[i][j] - m) ** 2 for j, m in zip(feats, cent[c])) for c in (0, 1)}
        out.append(0 if d[0] <= d[1] else 1)
    return out


def selection_leakage(n: int = 50, d: int = 1000, k: int = 20, folds: int = 5, seed: int = 0):
    """CV accuracy on pure noise when features are selected before (wrong) or inside (right) CV."""
    rng = random.Random(seed)
    X = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    y = [i % 2 for i in range(n)]
    rng.shuffle(y)
    idx = list(range(n))
    rng.shuffle(idx)
    fold_of = {i: f % folds for f, i in enumerate(idx)}
    wrong_feats = top_features(X, y, list(range(n)), k)
    acc = {"wrong": 0, "right": 0}
    for f in range(folds):
        test = [i for i in range(n) if fold_of[i] == f]
        train = [i for i in range(n) if fold_of[i] != f]
        for name, feats in (("wrong", wrong_feats), ("right", top_features(X, y, train, k))):
            pred = centroid_predict(X, y, train, test, feats)
            acc[name] += sum(p == y[i] for p, i in zip(pred, test))
    return {name: c / n for name, c in acc.items()}


def group_leakage(customers: int = 100, rows_per: int = 5, d: int = 5, seed: int = 0):
    """1-NN accuracy when rows of the same customer share static features and the label is a
    customer trait unrelated to the features: random split versus split by customer."""
    rng = random.Random(seed)
    data = []
    for c in range(customers):
        z = [rng.gauss(0, 1) for _ in range(d)]
        label = rng.randint(0, 1)
        for _ in range(rows_per):
            data.append((c, [v + rng.gauss(0, 0.05) for v in z], label))

    def one_nn(train, test):
        ok = 0
        for _, x, y in test:
            _, _, yy = min(train, key=lambda r: sum((a - b) ** 2 for a, b in zip(r[1], x)))
            ok += yy == y
        return ok / len(test)

    rows = data[:]
    rng.shuffle(rows)
    cut = int(0.8 * len(rows))
    random_split = one_nn(rows[:cut], rows[cut:])
    ids = list(range(customers))
    rng.shuffle(ids)
    test_ids = set(ids[: customers // 5])
    group_split = one_nn([r for r in data if r[0] not in test_ids], [r for r in data if r[0] in test_ids])
    return {"random": random_split, "group": group_split}
