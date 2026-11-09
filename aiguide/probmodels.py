"""Probabilistic models: Naive Bayes, mixture models and EM (chapter: Probabilistic Models: Naive Bayes, Mixture Models
and EM).

Every experiment has a known answer. Gaussian classes with diagonal covariance satisfy the Naive Bayes assumption and have
a closed-form Bayes error; synthetic documents are drawn from known multinomial word distributions, so the true model is
the Bayes classifier; Gaussian mixtures are sampled from known parameters; the ELBO identity is checked to machine
precision. Requires numpy; comparisons use scikit-learn (imported inside the functions).
"""
import math

import numpy as np


# ---------------------------------------------- listings
def nb_fit(X, y, alpha=1.0):
    """Multinomial Naive Bayes. X: (n, V) word counts, y: 0/1.
    Returns log priors (2,) and log word probabilities (2, V)
    with Laplace (add-alpha) smoothing."""
    counts = np.array([X[y == c].sum(axis=0) for c in (0, 1)])
    log_prior = np.log(np.bincount(y, minlength=2) / len(y))
    smoothed = counts + alpha
    log_like = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
    return log_prior, log_like


def nb_posterior(X, log_prior, log_like):
    """P(class | document) from summed log probabilities."""
    s = X @ log_like.T + log_prior               # (n, 2) log joint
    s -= s.max(axis=1, keepdims=True)            # avoid underflow
    p = np.exp(s)
    return p / p.sum(axis=1, keepdims=True)


def e_step(X, pi, mu, cov):
    """Responsibilities r[i, k] = P(z_i = k | x_i) of a Gaussian
    mixture, and the log-likelihood of the data."""
    n, d = X.shape
    logp = np.empty((n, len(pi)))
    for k in range(len(pi)):
        diff = X - mu[k]
        L = np.linalg.cholesky(cov[k])
        sol = np.linalg.solve(L, diff.T)
        logdet = 2 * np.log(np.diag(L)).sum()
        logp[:, k] = (np.log(pi[k]) - 0.5 * (sol ** 2).sum(0)
                      - 0.5 * (logdet + d * math.log(2 * math.pi)))
    m = logp.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logp - m).sum(axis=1))
    return np.exp(logp - lse[:, None]), float(lse.sum())


def m_step(X, r, reg=1e-6):
    """Weighted maximum likelihood of weights, means, covariances."""
    nk = r.sum(axis=0)
    pi = nk / len(X)
    mu = (r.T @ X) / nk[:, None]
    cov = []
    for k in range(r.shape[1]):
        diff = X - mu[k]
        cov.append((r[:, k, None] * diff).T @ diff / nk[k]
                   + reg * np.eye(X.shape[1]))
    return pi, mu, np.array(cov)


# ---------------------------------------------- 2.1 the hand-worked spam example
VOCAB = ["miễn phí", "trúng", "thưởng", "họp", "báo cáo"]
SPAM_DOCS = [[1, 1, 1, 0, 0], [2, 1, 1, 0, 0], [0, 1, 1, 0, 0]]
HAM_DOCS = [[0, 0, 0, 1, 1], [1, 0, 0, 0, 1], [0, 0, 0, 2, 1]]


def spam_example(alpha: float = 1.0) -> dict:
    """Train on the six documents (class 1 = spam) and score the query 'trúng thưởng họp'."""
    X = np.array(HAM_DOCS + SPAM_DOCS)
    y = np.array([0, 0, 0, 1, 1, 1])
    lp, ll = nb_fit(X, y, alpha)
    q = np.array([[0, 1, 1, 1, 0]])
    joint = np.exp(q @ ll.T + lp)[0]
    return {"word_prob": np.exp(ll).tolist(), "joint": joint.tolist(), "p_spam": float(nb_posterior(q, lp, ll)[0, 1])}


def spam_example_sklearn() -> float:
    from sklearn.naive_bayes import MultinomialNB
    X = np.array(HAM_DOCS + SPAM_DOCS)
    y = np.array([0, 0, 0, 1, 1, 1])
    return float(MultinomialNB(alpha=1.0).fit(X, y).predict_proba(np.array([[0, 1, 1, 1, 0]]))[0, 1])


# ---------------------------------------------- 1. generative versus discriminative
def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def gaussian_classes(n: int, d: int = 20, shift: float = 0.3, copies: int = 0, seed: int = 0):
    """Equal-prior classes N(+-shift/2 * 1, I) in d dimensions (Naive Bayes holds). With copies > 0, feature 0 is
    repeated `copies` extra times with small noise, violating conditional independence."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, d)) + np.where(y == 1, shift / 2, -shift / 2)[:, None]
    if copies:
        X = np.c_[X, X[:, [0]] + 0.1 * rng.normal(size=(n, copies))]
    return X, y


def bayes_error_gaussian(d: int = 20, shift: float = 0.3) -> float:
    return phi(-math.sqrt(d) * shift / 2)


def learning_curves(sizes=(10, 2000), seeds: int = 50, n_test: int = 10000) -> dict:
    """Test error of Gaussian Naive Bayes and logistic regression (C = 1) by training size, mean over seeds, on classes
    where the Naive Bayes assumption holds; Bayes error for reference."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    Xte, yte = gaussian_classes(n_test, seed=99999)
    out = {"nb": {}, "lr": {}}
    for n in sizes:
        e_nb, e_lr = [], []
        for s in range(seeds):
            X, y = gaussian_classes(n, seed=s * 1000 + n)
            if len(set(y)) < 2:
                y[0] = 1 - y[0]
            e_nb.append(np.mean(GaussianNB().fit(X, y).predict(Xte) != yte))
            e_lr.append(np.mean(LogisticRegression(C=1.0, max_iter=1000).fit(X, y).predict(Xte) != yte))
        out["nb"][n], out["lr"][n] = float(np.mean(e_nb)), float(np.mean(e_lr))
    out["bayes"] = bayes_error_gaussian()
    return out


def binary_classes(n: int, d: int = 50, delta: float = 0.1, dup: int = 0, flip: float = 0.05, seed: int = 0):
    """Equal-prior classes of d binary features, each 1 with probability 0.5 +- delta independently given the class (Naive
    Bayes holds). With dup > 0, each of the first 5 features is copied dup times, every copy flipped with probability
    `flip` independently of the class: the copies carry no new information but violate conditional independence."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = (rng.random((n, d)) < np.where(y == 1, 0.5 + delta, 0.5 - delta)[:, None]).astype(float)
    if dup:
        C = np.repeat(X[:, :5], dup, axis=1)
        C = np.where(rng.random(C.shape) < flip, 1 - C, C)
        X = np.c_[X, C]
    return X, y


def bayes_error_binary(d: int = 50, delta: float = 0.1) -> float:
    """Exact Bayes error: predict the class with more ones; S ~ Binomial(d, 0.5 + delta), ties split evenly. The copies
    of the dup setting are independent of the class given the originals, so the same value holds there."""
    p = 0.5 + delta
    pmf = [math.comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range(d + 1)]
    return sum(pmf[k] for k in range(d + 1) if 2 * k < d) + (0.5 * pmf[d // 2] if d % 2 == 0 else 0.0)


def ng_jordan(sizes=(10, 20, 50, 200, 2000, 10000), seeds: int = 20, n_test: int = 20000) -> dict:
    """Test error of Bernoulli Naive Bayes (alpha 1) and logistic regression (C = 1) by training size, mean over seeds,
    when independence holds (dup 0) and when it is violated (dup 4)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import BernoulliNB
    out = {"bayes": bayes_error_binary()}
    for dup in (0, 4):
        Xte, yte = binary_classes(n_test, dup=dup, seed=999)
        S = Xte[:, :50].sum(axis=1)
        out[(dup, "bayes_test")] = float(np.mean(np.where(S == 25, 0.5, (S > 25) != yte)))
        for n in sizes:
            e_nb, e_lr = [], []
            for s in range(seeds):
                X, y = binary_classes(n, dup=dup, seed=s * 1000 + n)
                if len(set(y)) < 2:
                    y[0] = 1 - y[0]
                e_nb.append(np.mean(BernoulliNB(alpha=1.0).fit(X, y).predict(Xte) != yte))
                e_lr.append(np.mean(LogisticRegression(C=1.0, max_iter=3000).fit(X, y).predict(Xte) != yte))
            out[(dup, n)] = (float(np.mean(e_nb)), float(np.mean(e_lr)))
    return out


def calibration_binary(n: int = 2000, n_test: int = 20000, seed: int = 0) -> dict:
    """Mean log loss and share of test predictions with confidence above 0.99, for Naive Bayes and logistic regression,
    with independent features (dup 0) and with copies (dup 4)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.naive_bayes import BernoulliNB
    out = {}
    for dup in (0, 4):
        X, y = binary_classes(n, dup=dup, seed=seed)
        Xte, yte = binary_classes(n_test, dup=dup, seed=seed + 1)
        for name, m in (("nb", BernoulliNB(alpha=1.0)), ("lr", LogisticRegression(C=1.0, max_iter=3000))):
            p = np.clip(m.fit(X, y).predict_proba(Xte)[:, 1], 1e-15, 1 - 1e-15)
            out[(name, dup)] = {"logloss": float(log_loss(yte, p)), "conf": float(np.mean(np.maximum(p, 1 - p) > 0.99))}
    return out


# ---------------------------------------------- 2. Naive Bayes for text on synthetic documents
def text_world(V: int = 2000, seed: int = 0):
    """Two classes of documents with known multinomial word distributions: a shared Zipf base, each class tilted on its
    own subset of words."""
    rng = np.random.default_rng(seed)
    base = 1 / np.arange(1, V + 1) ** 1.1
    rng.shuffle(base)
    theta = []
    for c in range(2):
        tilt = np.exp(0.8 * rng.normal(size=V) * (rng.random(V) < 0.2))
        p = base * tilt
        theta.append(p / p.sum())
    return np.array(theta)


def sample_docs(theta, n_per_class: int, length: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.multinomial(length, theta[c], size=n_per_class) for c in (0, 1)])
    return X, np.repeat([0, 1], n_per_class)


def text_experiment(sizes=(5, 20, 100, 1000), alphas=(0.0, 0.01, 0.1, 1.0, 10.0), n_test: int = 5000,
                    seeds: int = 5) -> dict:
    """Test error of multinomial Naive Bayes by training documents per class and smoothing alpha, against the Bayes
    classifier (the true word distributions). With alpha = 0, a word unseen in a class gives log 0; ties go to class 0."""
    theta = text_world()
    Xte, yte = sample_docs(theta, n_test // 2, seed=777)
    lt = np.log(theta)
    bayes = float(np.mean((Xte @ lt[1] > Xte @ lt[0]).astype(int) != yte))
    out = {"bayes": bayes, "err": {}}
    for n in sizes:
        for a in alphas:
            errs = []
            for s in range(seeds):
                X, y = sample_docs(theta, n, seed=s * 100 + n)
                lp, ll = nb_fit(X, y, a) if a > 0 else _nb_fit_zero(X, y)
                with np.errstate(invalid="ignore"):
                    sc = Xte @ np.where(np.isinf(ll), -1e300, ll).T + lp
                pred = (sc[:, 1] > sc[:, 0]).astype(int)
                errs.append(np.mean(pred != yte))
            out["err"][(n, a)] = float(np.mean(errs))
    return out


def _nb_fit_zero(X, y):
    counts = np.array([X[y == c].sum(axis=0) for c in (0, 1)]).astype(float)
    with np.errstate(divide="ignore"):
        log_like = np.log(counts / counts.sum(axis=1, keepdims=True))
    return np.log(np.bincount(y, minlength=2) / len(y)), log_like


def unseen_share(n: int = 20, seed: int = 0) -> float:
    """Share of test documents containing at least one word unseen in some class's training data (n docs per class)."""
    theta = text_world()
    X, y = sample_docs(theta, n, seed=seed * 100 + n)
    Xte, _ = sample_docs(theta, 2500, seed=777)
    seen = np.array([X[y == c].sum(axis=0) > 0 for c in (0, 1)])
    bad = ((Xte > 0) & ~(seen[0] & seen[1])).any(axis=1)
    return float(bad.mean())


# ---------------------------------------------- 3--4. Gaussian mixtures and EM
EM_X = np.array([1.0, 2.0, 3.0, 6.0])


def em_hand_example() -> dict:
    """One EM iteration on four 1-D points, two components, start mu = (2, 4), variances 1, weights 1/2."""
    X = EM_X[:, None]
    pi, mu, cov = np.array([0.5, 0.5]), np.array([[2.0], [4.0]]), np.array([[[1.0]], [[1.0]]])
    r, ll0 = e_step(X, pi, mu, cov)
    pi1, mu1, cov1 = m_step(X, r, reg=0.0)
    _, ll1 = e_step(X, pi1, mu1, cov1)
    return {"r1": r[:, 0].tolist(), "nk": r.sum(0).tolist(), "pi": pi1.tolist(), "mu": mu1[:, 0].tolist(),
            "var": cov1[:, 0, 0].tolist(), "ll0": ll0, "ll1": ll1}


TRUE_PI = np.array([0.5, 0.3, 0.2])
TRUE_MU = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.5]])
TRUE_COV = np.array([[[3.0, 0.0], [0.0, 0.3]], [[0.3, 0.0], [0.0, 3.0]], [[1.0, 0.8], [0.8, 1.0]]])


def sample_gmm(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    z = rng.choice(3, size=n, p=TRUE_PI)
    X = np.array([rng.multivariate_normal(TRUE_MU[k], TRUE_COV[k]) for k in z])
    return X, z


def run_em(X, K, seed, iters: int = 300, tol: float = 1e-8):
    """EM from K random data points as means, identity covariances, equal weights; returns parameters and the
    log-likelihood trace."""
    rng = np.random.default_rng(seed)
    mu = X[rng.choice(len(X), K, replace=False)]
    pi, cov = np.full(K, 1 / K), np.array([np.eye(X.shape[1])] * K)
    trace = []
    for _ in range(iters):
        r, ll = e_step(X, pi, mu, cov)
        trace.append(ll)
        if len(trace) > 1 and trace[-1] - trace[-2] < tol:
            break
        pi, mu, cov = m_step(X, r)
    return pi, mu, cov, trace


def gmm_experiment(n: int = 1000, restarts: int = 20, seed: int = 0) -> dict:
    """EM from scratch on a 3-component mixture with known parameters: monotone log-likelihood, share of restarts reaching
    the best optimum, agreement with scikit-learn, clustering accuracy (adjusted Rand index) of GMM and k-means, BIC by K."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    X, z = sample_gmm(n, seed)
    runs = [run_em(X, 3, seed=s) for s in range(restarts)]
    finals = np.array([r[3][-1] for r in runs])
    best = int(np.argmax(finals))
    monotone = all(np.all(np.diff(r[3]) > -1e-9) for r in runs)
    pi, mu, cov, trace = runs[best]
    r, _ = e_step(X, pi, mu, cov)
    sk = GaussianMixture(3, n_init=10, random_state=0).fit(X)
    true_ll = e_step(X, TRUE_PI, TRUE_MU, TRUE_COV)[1]
    km = KMeans(3, n_init=10, random_state=0).fit(X)
    bic = {}
    for K in range(1, 7):
        g = GaussianMixture(K, n_init=5, random_state=0).fit(X)
        bic[K] = float(g.bic(X))
    return {"best_ll": float(finals.max()), "share_best": float(np.mean(finals > finals.max() - 1e-3)),
            "worst_ll": float(finals.min()), "monotone": monotone, "iters_best": len(trace),
            "sk_ll": float(sk.score(X) * n), "true_ll": true_ll, "pi": sorted(pi.tolist()),
            "ari_gmm": float(adjusted_rand_score(z, r.argmax(1))), "ari_km": float(adjusted_rand_score(z, km.labels_)),
            "bic": bic}


# ---------------------------------------------- 5. the ELBO identity
def elbo_check(seed: int = 0) -> dict:
    """For the 4-point example at the starting parameters: log p(x) = ELBO(q) + KL(q || posterior) for a uniform q and
    for the E-step q; the gap of the uniform q, and that the E-step makes it zero."""
    X = EM_X[:, None]
    pi, mu, cov = np.array([0.5, 0.5]), np.array([[2.0], [4.0]]), np.array([[[1.0]], [[1.0]]])
    post, ll = e_step(X, pi, mu, cov)
    logjoint = np.log(pi) - 0.5 * (X - mu[:, 0]) ** 2 - 0.5 * math.log(2 * math.pi)
    out = {"ll": ll}
    for name, q in (("uniform", np.full_like(post, 0.5)), ("estep", post)):
        elbo = float(np.sum(q * (logjoint - np.log(q))))
        klq = float(np.sum(q * (np.log(q) - np.log(post))))
        out[name] = {"elbo": elbo, "kl": klq}
    return out


def nj_points() -> dict:
    """Figure coordinates: (training size, mean test error) of Naive Bayes and logistic regression with copied features."""
    r = ng_jordan()
    sizes = (10, 20, 50, 200, 2000, 10000)
    return {"nb": [(n, round(r[(4, n)][0], 3)) for n in sizes], "lr": [(n, round(r[(4, n)][1], 3)) for n in sizes]}
