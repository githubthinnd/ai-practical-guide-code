"""Distance-based and kernel methods (chapter: Distance-Based and Kernel Methods).

Every experiment has a known answer. Two Gaussian classes with identity covariance have a closed-form Bayes error and a
computable asymptotic 1-NN error; the "XOR" problem has a known Bayes error equal to its label-noise rate; the hard-margin
example is solvable by hand; random Fourier features are compared with the exact Gaussian kernel. Requires numpy; the SVM
experiments use scikit-learn (imported inside the functions).
"""
import math

import numpy as np


# ---------------------------------------------- listings
def knn_predict(X_train, y_train, X, k):
    """Majority vote of the k nearest training points
    (Euclidean distance); labels 0/1, k odd."""
    d2 = ((X[:, None, :] - X_train[None, :, :]) ** 2).sum(-1)
    nearest = np.argsort(d2, axis=1)[:, :k]
    return (y_train[nearest].mean(axis=1) > 0.5).astype(int)


def svm_subgradient(X, y, C=1.0, steps=20000, lr=0.1):
    """Soft-margin linear SVM, labels +1/-1. Minimizes
    0.5|w|^2 + C sum max(0, 1 - y(w.x + b)) by subgradient
    descent with step lr/sqrt(t+1); returns the best iterate."""
    w, b = np.zeros(X.shape[1]), 0.0
    best = (np.inf, w, b)
    for t in range(steps):
        m = y * (X @ w + b)
        obj = 0.5 * w @ w + C * np.maximum(0, 1 - m).sum()
        if obj < best[0]:
            best = (obj, w.copy(), b)
        viol = m < 1
        gw = w - C * (y[viol, None] * X[viol]).sum(axis=0)
        gb = -C * y[viol].sum()
        eta = lr / math.sqrt(t + 1)
        w, b = w - eta * gw, b - eta * gb
    return best[1], best[2]


def poly_kernel(X, Z, degree=2, c=1.0):
    """k(x, z) = (x.z + c)^degree for all rows of X and Z."""
    return (X @ Z.T + c) ** degree


def rbf_kernel(X, Z, gamma):
    """k(x, z) = exp(-gamma |x - z|^2) for all rows."""
    d2 = ((X[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * d2)


def random_fourier_features(X, D, gamma, seed=0):
    """D random features whose inner products approximate
    the RBF kernel exp(-gamma |x - z|^2)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, math.sqrt(2 * gamma), (X.shape[1], D))
    b = rng.uniform(0.0, 2 * math.pi, D)
    return math.sqrt(2.0 / D) * np.cos(X @ W + b)


# ---------------------------------------------- data with known answers
def phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def two_gaussians(n: int, delta: float = 2.0, d_noise: int = 0, seed: int = 0):
    """Equal-prior classes N((+-delta/2, 0), I) in 2-D, plus d_noise irrelevant N(0, 1) features. Labels 0/1."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 2 + d_noise))
    X[:, 0] += np.where(y == 1, delta / 2, -delta / 2)
    return X, y


def bayes_error(delta: float = 2.0) -> float:
    return phi(-delta / 2)


def asymptotic_1nn_error(delta: float = 2.0, grid: int = 200001) -> float:
    """E[2 eta (1 - eta)], the large-sample error of 1-NN (Cover and Hart), by quadrature over the informative axis."""
    x = np.linspace(-12, 12, grid)
    p1 = np.exp(-(x - delta / 2) ** 2 / 2)
    p0 = np.exp(-(x + delta / 2) ** 2 / 2)
    eta = p1 / (p0 + p1)
    dens = 0.5 * (p0 + p1) / math.sqrt(2 * math.pi)
    return float(np.sum(2 * eta * (1 - eta) * dens) * (x[1] - x[0]))


def xor_data(n: int, noise: float = 0.1, seed: int = 0):
    """Uniform points on [-1, 1]^2, label 1 if x1 x2 > 0, each label flipped with probability `noise` (the Bayes error)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    flip = rng.random(n) < noise
    return X, np.where(flip, 1 - y, y)


# ---------------------------------------------- 1. k-nearest neighbors
def knn_experiment(ks=(1, 5, 15, 51, 151), n_train: int = 1000, n_test: int = 5000, seeds: int = 10) -> dict:
    """Test error of k-NN on two Gaussians (delta 2), mean over seeds, against the Bayes error, the asymptotic 1-NN error
    and the Cover--Hart bound 2R*(1 - R*)."""
    rows = {k: [] for k in ks}
    big = []
    for s in range(seeds):
        Xtr, ytr = two_gaussians(n_train, seed=s)
        Xte, yte = two_gaussians(n_test, seed=1000 + s)
        for k in ks:
            rows[k].append(float(np.mean(knn_predict(Xtr, ytr, Xte, k) != yte)))
    for s in range(3):                                          # 1-NN with many training points
        Xtr, ytr = two_gaussians(20000, seed=50 + s)
        Xte, yte = two_gaussians(2000, seed=2000 + s)
        big.append(float(np.mean(knn_predict(Xtr, ytr, Xte, 1) != yte)))
    rstar = bayes_error()
    return {"rows": {k: float(np.mean(v)) for k, v in rows.items()}, "bayes": rstar, "asym_1nn": asymptotic_1nn_error(),
            "bound": 2 * rstar * (1 - rstar), "big_1nn": float(np.mean(big))}


def scaling_experiment(k: int = 15, n_train: int = 1000, n_test: int = 5000, scale: float = 1000.0, seed: int = 0) -> dict:
    """Informative feature x1 (std 1) plus an irrelevant feature measured in large units (std `scale`): k-NN error raw
    and after standardization (statistics of the training set)."""
    rng = np.random.default_rng(seed)
    Xtr, ytr = two_gaussians(n_train, seed=seed)
    Xte, yte = two_gaussians(n_test, seed=seed + 1000)
    Xtr = np.c_[Xtr[:, 0], scale * rng.normal(size=n_train)]
    Xte = np.c_[Xte[:, 0], scale * rng.normal(size=n_test)]
    raw = float(np.mean(knn_predict(Xtr, ytr, Xte, k) != yte))
    mu, sd = Xtr.mean(0), Xtr.std(0)
    std = float(np.mean(knn_predict((Xtr - mu) / sd, ytr, (Xte - mu) / sd, k) != yte))
    return {"raw": raw, "standardized": std}


# ---------------------------------------------- 1.2 the curse of dimensionality
def edge_for_fraction(frac: float, d: int) -> float:
    """Edge of a sub-cube of the unit cube holding a fraction `frac` of uniform data."""
    return frac ** (1 / d)


def distance_contrast(dims=(2, 10, 100, 1000), n: int = 1000, queries: int = 100, seed: int = 0) -> dict:
    """Mean of (max - min) / min distance from a uniform query to n uniform points in [0, 1]^d."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in dims:
        P = rng.random((n, d))
        Q = rng.random((queries, d))
        D = np.sqrt(((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        out[d] = float(np.mean((D.max(1) - D.min(1)) / D.min(1)))
    return out


def noise_dims_experiment(noise_dims=(0, 10, 100), k: int = 15, n_train: int = 1000, n_test: int = 2000,
                          seeds: int = 5) -> dict:
    """k-NN error on two Gaussians with added irrelevant dimensions (mean over seeds)."""
    out = {}
    for m in noise_dims:
        errs = []
        for s in range(seeds):
            Xtr, ytr = two_gaussians(n_train, d_noise=m, seed=s)
            Xte, yte = two_gaussians(n_test, d_noise=m, seed=1000 + s)
            errs.append(float(np.mean(knn_predict(Xtr, ytr, Xte, k) != yte)))
        out[m] = float(np.mean(errs))
    return out


# ---------------------------------------------- 2. support vector machines
HARD_X = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [3.0, 1.0], [3.0, -1.0], [4.0, 0.0]])
HARD_Y = np.array([-1, -1, -1, 1, 1, 1])


def hard_margin_example() -> dict:
    """The hand-solved hard-margin problem, checked with scikit-learn (very large C)."""
    from sklearn.svm import SVC
    m = SVC(kernel="linear", C=1e8).fit(HARD_X, HARD_Y)
    w = m.coef_[0]
    alpha = np.zeros(len(HARD_Y))
    alpha[m.support_] = np.abs(m.dual_coef_[0])
    return {"w": w.tolist(), "b": float(m.intercept_[0]), "support": sorted(m.support_.tolist()), "alpha": alpha.tolist(),
            "margin": float(2 / np.linalg.norm(w))}


def svm_objective(w, b, X, y, C):
    return float(0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum())


def soft_margin_experiment(Cs=(0.001, 0.01, 0.1, 1.0, 10.0), n_train: int = 400, n_test: int = 20000,
                           seed: int = 0) -> dict:
    """Linear soft-margin SVM (scikit-learn) on two Gaussians: support vectors, margin width 2/|w|, training and test
    error against the Bayes error; and the subgradient listing against scikit-learn's objective at C = 0.1."""
    from sklearn.svm import SVC
    Xtr, ytr = two_gaussians(n_train, seed=seed)
    Xte, yte = two_gaussians(n_test, seed=seed + 1000)
    s_tr, s_te = 2 * ytr - 1, 2 * yte - 1
    rows = []
    for C in Cs:
        m = SVC(kernel="linear", C=C).fit(Xtr, s_tr)
        w = m.coef_[0]
        rows.append({"C": C, "n_sv": int(len(m.support_)), "margin": float(2 / np.linalg.norm(w)),
                     "train": float(np.mean(m.predict(Xtr) != s_tr)), "test": float(np.mean(m.predict(Xte) != s_te))})
    m = SVC(kernel="linear", C=0.1).fit(Xtr, s_tr)
    w_sub, b_sub = svm_subgradient(Xtr, s_tr.astype(float), C=0.1)
    return {"rows": rows, "bayes": bayes_error(), "obj_sklearn": svm_objective(m.coef_[0], m.intercept_[0], Xtr, s_tr, 0.1),
            "obj_sub": svm_objective(w_sub, b_sub, Xtr, s_tr, 0.1),
            "test_sub": float(np.mean(np.sign(Xte @ w_sub + b_sub) != s_te))}


def hinge_vs_logistic(n_train: int = 400, n_test: int = 20000, seed: int = 0) -> dict:
    """Losses at a few margins, and a linear SVM against logistic regression on the same data: test errors, share of test
    points on which they agree, and the angle between their weight vectors."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    z = [-1.0, 0.0, 1.0, 2.0]
    losses = [(v, max(0.0, 1 - v), math.log(1 + math.exp(-v))) for v in z]
    Xtr, ytr = two_gaussians(n_train, seed=seed)
    Xte, yte = two_gaussians(n_test, seed=seed + 1000)
    svm = SVC(kernel="linear", C=1.0).fit(Xtr, ytr)
    lr = LogisticRegression(C=1.0).fit(Xtr, ytr)
    ws, wl = svm.coef_[0], lr.coef_[0]
    cos = float(ws @ wl / np.linalg.norm(ws) / np.linalg.norm(wl))
    ps, pl = svm.predict(Xte), lr.predict(Xte)
    return {"losses": losses, "svm": float(np.mean(ps != yte)), "logreg": float(np.mean(pl != yte)),
            "agree": float(np.mean(ps == pl)), "angle_deg": math.degrees(math.acos(min(1.0, cos)))}


# ---------------------------------------------- 3. the kernel trick
def phi_poly2(x):
    """Explicit feature map of (x.z + 1)^2 for 2-D x."""
    x1, x2 = x
    r2 = math.sqrt(2)
    return np.array([1.0, r2 * x1, r2 * x2, x1 * x1, x2 * x2, r2 * x1 * x2])


def kernel_example() -> dict:
    x, z = np.array([1.0, 2.0]), np.array([3.0, 1.0])
    return {"dot": float(x @ z), "poly": float(poly_kernel(x[None], z[None])[0, 0]), "explicit": float(phi_poly2(x) @ phi_poly2(z)),
            "sqdist": float(((x - z) ** 2).sum()), "rbf": float(rbf_kernel(x[None], z[None], 0.5)[0, 0])}


def xor_experiment(gammas=(0.1, 1.0, 10.0, 100.0, 1000.0), C: float = 1.0, n_train: int = 1000, n_test: int = 10000,
                   seeds: int = 5) -> dict:
    """SVMs on the noisy XOR problem (Bayes error 0.10): linear, polynomial of degree 2, RBF for several gamma; test
    error, training error and number of support vectors, mean over seeds."""
    from sklearn.svm import SVC
    acc = {}
    for s in range(seeds):
        Xtr, ytr = xor_data(n_train, seed=s)
        Xte, yte = xor_data(n_test, seed=1000 + s)
        models = {"linear": SVC(kernel="linear", C=C), "poly2": SVC(kernel="poly", degree=2, coef0=1.0, gamma=1.0, C=C)}
        models.update({f"rbf{g:g}": SVC(kernel="rbf", gamma=g, C=C) for g in gammas})
        for name, m in models.items():
            m.fit(Xtr, ytr)
            acc.setdefault(name, []).append((np.mean(m.predict(Xte) != yte), np.mean(m.predict(Xtr) != ytr), len(m.support_)))
    return {k: dict(zip(("test", "train", "n_sv"), map(float, np.mean(v, axis=0)))) for k, v in acc.items()}


# ---------------------------------------------- 4. kernel methods in practice
def rff_experiment(Ds=(10, 100, 1000, 10000), gamma: float = 10.0, n: int = 300, n_train: int = 1000,
                   n_test: int = 10000, seeds: int = 5) -> dict:
    """Mean absolute error of the random-feature approximation of the RBF Gram matrix on n XOR points, and the test error
    of a linear SVM (C = 1) on D = 100 and 1000 random features, mean over the seeds of xor_experiment."""
    from sklearn.svm import LinearSVC
    X, _ = xor_data(n, seed=0)
    K = rbf_kernel(X, X, gamma)
    err = {}
    for D in Ds:
        Z = random_fourier_features(X, D, gamma, seed=1)
        err[D] = float(np.mean(np.abs(Z @ Z.T - K)))
    test = {}
    for D in (100, 1000):
        e = []
        for s in range(seeds):
            Xtr, ytr = xor_data(n_train, seed=s)
            Xte, yte = xor_data(n_test, seed=1000 + s)
            Z = random_fourier_features(np.r_[Xtr, Xte], D, gamma, seed=7 + s)
            lin = LinearSVC(C=1.0, max_iter=50000).fit(Z[:n_train], ytr)
            e.append(np.mean(lin.predict(Z[n_train:]) != yte))
        test[D] = float(np.mean(e))
    return {"err": err, "test": test}


def gram_memory_gib(n: int, bytes_per: int = 8) -> float:
    return n * n * bytes_per / 2 ** 30


def xor_points() -> dict:
    """Figure coordinates: (gamma, mean test error) and (gamma, mean training error) of the RBF SVMs on noisy XOR."""
    r = xor_experiment()
    gs = (0.1, 1.0, 10.0, 100.0, 1000.0)
    return {"test": [(g, round(r[f"rbf{g:g}"]["test"], 3)) for g in gs],
            "train": [(g, round(r[f"rbf{g:g}"]["train"], 3)) for g in gs]}
