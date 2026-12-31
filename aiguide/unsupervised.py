"""Unsupervised learning (chapter: Unsupervised Learning).

Every experiment plants the structure it asks the method to find, so the answer is known: Gaussian clusters with
known labels, rings and half-moons that are clusters by connectivity but not by distance to a centre, a low-rank
signal under known isotropic noise, anomalies placed far away (global) or between dense clusters (local), and, for
customer segmentation, the P01 table, which was generated with no cluster structure at all. k-means, k-means++,
PCA and the Mahalanobis score are written out; the rest uses scikit-learn and SciPy. Requires numpy, scipy and
scikit-learn.
"""
import numpy as np


# ---------------------------------------------- listings
def kmeanspp_init(X, k, rng):
    """k-means++ seeding: each new centre is a data point drawn
    with probability proportional to its squared distance to
    the nearest centre chosen so far."""
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = ((X[:, None, :] - np.array(centres)) ** 2).sum(-1)
        p = d2.min(axis=1)
        centres.append(X[rng.choice(len(X), p=p / p.sum())])
    return np.array(centres)


def kmeans(X, k, rng, init="k-means++", max_iter=300):
    """Lloyd's algorithm: assign each point to its nearest
    centre, move each centre to the mean of its points, repeat
    until the assignment no longer changes."""
    if init == "k-means++":
        C = kmeanspp_init(X, k, rng)
    else:
        C = X[rng.choice(len(X), k, replace=False)]
    labels = None
    for _ in range(max_iter):
        d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = d2.argmin(axis=1)
        if labels is not None and (new == labels).all():
            break
        labels = new
        C = np.array([X[labels == j].mean(0) if (labels == j).any()
                      else C[j] for j in range(k)])
    return labels, C, d2.min(axis=1).sum()


def pca(X, r):
    """PCA by SVD of the centred data: principal directions,
    their variances, and the coordinates of every point."""
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    variances = s ** 2 / (len(X) - 1)
    return Vt[:r], variances, Xc @ Vt[:r].T


def mahalanobis_scores(X, mean, cov):
    """Squared Mahalanobis distance of each row to a Gaussian
    model; chi-square with d degrees of freedom if the model
    holds, so large values are unlikely."""
    diff = X - mean
    return np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff)


# ---------------------------------------------- helpers
def ari(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def blobs(n_per: int = 200, k: int = 8, spread: float = 1.0, box: float = 20.0, seed: int = 0):
    """k Gaussian clusters with centres drawn uniformly in a box, at least 4 * spread apart."""
    rng = np.random.default_rng(seed)
    centres = []
    while len(centres) < k:
        c = rng.uniform(-box / 2, box / 2, 2)
        if all(np.linalg.norm(c - d) > 4 * spread for d in centres):
            centres.append(c)
    centres = np.array(centres)
    X = np.vstack([c + spread * rng.standard_normal((n_per, 2)) for c in centres])
    y = np.repeat(np.arange(k), n_per)
    return X, y, centres


def sse(X, labels) -> float:
    return float(sum(((X[labels == j] - X[labels == j].mean(0)) ** 2).sum() for j in np.unique(labels)))


# ---------------------------------------------- 1.1 k-means and k-means++
def init_experiment(runs: int = 200, k: int = 8, seed: int = 0) -> dict:
    """Random versus k-means++ initialisation on 8 planted clusters: mean SSE relative to the SSE of the planted
    labels, share of runs within 1% of it, mean ARI with the planted labels, mean Lloyd iterations."""
    X, y, _ = blobs(k=k, seed=seed)
    ref = sse(X, y)
    out = {"reference_sse": ref}
    for init in ("random", "k-means++"):
        rng = np.random.default_rng(seed)
        ratios, aris = [], []
        for _ in range(runs):
            lab, _, s = kmeans(X, k, rng, init=init)
            ratios.append(s / ref)
            aris.append(ari(lab, y))
        r = np.array(ratios)
        out[init] = {"ratio": float(r.mean()), "near_opt": float((r < 1.01).mean()), "ari": float(np.mean(aris)),
                     "worst": float(r.max())}
    return out


def lloyd_example(x=(1.0, 2.0, 4.0, 8.0, 9.0, 10.0), c=(1.0, 2.0)):
    """Worked example: 1-D points, k = 2, start from the given centres; (labels, centres, SSE) per iteration."""
    x, C = np.array(x, dtype=float), np.array(c, dtype=float)
    steps = []
    for _ in range(5):
        lab = np.abs(x[:, None] - C[None]).argmin(axis=1)
        C_new = np.array([x[lab == j].mean() for j in range(2)])
        steps.append((lab.tolist(), C_new.tolist(), float(((x - C_new[lab]) ** 2).sum())))
        if np.allclose(C_new, C):
            break
        C = C_new
    return steps


# ---------------------------------------------- 1.2 hierarchical clustering
def bridged_blobs(n: int = 300, n_bridge: int = 30, seed: int = 0):
    """Two Gaussian clusters joined by a thin line of points (the bridge points belong to the nearer cluster)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, 2)) * 0.8 + [-5, 0]
    B = rng.standard_normal((n, 2)) * 0.8 + [5, 0]
    t = np.linspace(-3.5, 3.5, n_bridge)
    bridge = np.column_stack([t, 0.05 * rng.standard_normal(n_bridge)])
    X = np.vstack([A, B, bridge])
    y = np.concatenate([np.zeros(n), np.ones(n), (t > 0).astype(int)])
    return X, y


def linkage_experiment() -> dict:
    """ARI of agglomerative clustering (2 clusters) with each linkage, on well-separated blobs and on bridged blobs."""
    from scipy.cluster.hierarchy import fcluster, linkage
    out = {}
    Xb, yb = bridged_blobs()
    Xs, ys = Xb[:600], yb[:600]          # the same two clusters without the bridge
    for method in ("single", "complete", "average", "ward"):
        res = {}
        for name, (X, y) in (("separated", (Xs, ys)), ("bridged", (Xb, yb))):
            lab = fcluster(linkage(X, method=method), 2, criterion="maxclust")
            res[name] = ari(lab, y)
        out[method] = res
    return out


def single_linkage_example():
    """Worked example: merge order and merge heights of single linkage on five 1-D points."""
    from scipy.cluster.hierarchy import linkage
    x = np.array([[0.0], [1.0], [3.0], [7.0], [8.5]])
    return linkage(x, method="single")


# ---------------------------------------------- 1.3 DBSCAN
def shapes(n: int = 600, noise: float = 0.06, seed: int = 0) -> dict:
    from sklearn.datasets import make_circles, make_moons
    Xm, ym = make_moons(n, noise=noise, random_state=seed)
    Xc, yc = make_circles(n, noise=noise / 2, factor=0.4, random_state=seed)
    return {"moons": (Xm, ym), "rings": (Xc, yc)}


def dbscan_experiment(eps_values=(0.05, 0.1, 0.15, 0.3, 0.4), min_samples: int = 5) -> dict:
    """ARI of k-means (k = 2) and DBSCAN on two half-moons and two rings; DBSCAN's ARI, cluster count and noise share
    for several eps on the half-moons."""
    from sklearn.cluster import DBSCAN
    out = {}
    for name, (X, y) in shapes().items():
        rng = np.random.default_rng(0)
        lab, _, _ = kmeans(X, 2, rng)
        db = DBSCAN(eps=0.15, min_samples=min_samples).fit_predict(X)
        out[name] = {"kmeans": ari(lab, y), "dbscan": ari(db, y)}
    X, y = shapes()["moons"]
    sweep = []
    for eps in eps_values:
        db = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        sweep.append((eps, ari(db, y), int(len(set(db) - {-1})), float((db == -1).mean())))
    out["sweep"] = sweep
    return out


# ---------------------------------------------- 1.4 evaluating clustering without labels
def silhouette_experiment(ks=(2, 3, 4, 5, 6, 7, 8)) -> dict:
    """Silhouette of k-means for each k on 4 planted Gaussian clusters; and, on two rings, the silhouette of the true
    partition against that of the k-means partition."""
    from sklearn.metrics import silhouette_score
    X, y, _ = blobs(n_per=150, k=4, spread=1.0, box=16, seed=1)
    rows = []
    for k in ks:
        lab, _, _ = kmeans(X, k, np.random.default_rng(0))
        rows.append((k, float(silhouette_score(X, lab))))
    Xr, yr = shapes()["rings"]
    lab, _, _ = kmeans(Xr, 2, np.random.default_rng(0))
    return {"blobs": rows, "rings_true": float(silhouette_score(Xr, yr)), "rings_kmeans": float(silhouette_score(Xr, lab)),
            "rings_kmeans_ari": ari(lab, yr)}


# ---------------------------------------------- 2.1 PCA
def covariance_example() -> dict:
    """Worked example (the covariance matrix of the linear-algebra chapter): eigenvalues, first direction, explained
    variance ratio."""
    S = np.array([[4.0, 2.0], [2.0, 3.0]])
    w, V = np.linalg.eigh(S)
    v1 = V[:, 1] * np.sign(V[0, 1])
    return {"eigenvalues": w[::-1].tolist(), "v1": v1.tolist(), "ratio": float(w[1] / w.sum())}


def spiked_experiment(n: int = 1000, d: int = 50, signal=(10.0, 5.0, 2.0), noise: float = 1.0, seed: int = 0) -> dict:
    """Data = rank-3 signal (variances `signal` along random orthonormal directions) + isotropic noise of variance
    `noise`. Population covariance eigenvalues are signal + noise, then noise. Sample eigenvalues, explained variance
    of 3 components, and principal angles (degrees) between estimated and true 3-dimensional subspaces."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, len(signal))))
    Z = rng.standard_normal((n, len(signal))) * np.sqrt(signal)
    X = Z @ Q.T + np.sqrt(noise) * rng.standard_normal((n, d))
    W, var, _ = pca(X, len(signal))
    sv = np.linalg.svd(Q.T @ W.T, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(sv, -1, 1)))
    total = var.sum()
    return {"top": var[:5].tolist(), "population": [s + noise for s in signal] + [noise, noise],
            "explained3": float(var[:3].sum() / total), "population_explained3": float(sum(s + noise for s in signal) /
                                                                                   (sum(signal) + d * noise)),
            "angles": sorted(angles.tolist()), "tail_mean": float(var[3:].mean())}


def scaling_experiment(n: int = 2000, seed: int = 0) -> dict:
    """Customers described by age (years) and annual income (dollars), independent by construction: PCA
    without standardisation puts almost all variance on income."""
    rng = np.random.default_rng(seed)
    age = rng.normal(38, 10, n)
    income = rng.lognormal(np.log(12000), 0.5, n)
    X = np.column_stack([age, income])
    W_raw, var_raw, _ = pca(X, 2)
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    W_std, var_std, _ = pca(Xs, 2)
    return {"raw_ratio": float(var_raw[0] / var_raw.sum()), "raw_pc1": np.abs(W_raw[0]).tolist(),
            "std_ratio": float(var_std[0] / var_std.sum())}


# ---------------------------------------------- 2.2 t-SNE
def tsne_experiment(seed: int = 0) -> dict:
    """Three Gaussian clusters in 10 dimensions: A tight (sd 0.2), B loose (sd 2.0), both near each other (centres
    10 apart); C (sd 1.0) far away (centres 100 apart). Ratio of spreads and of inter-centre distances, before and
    after t-SNE (perplexity 30)."""
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(seed)
    d, n = 10, 150
    cA, cB, cC = np.zeros(d), np.r_[10.0, np.zeros(d - 1)], np.r_[0.0, 100.0, np.zeros(d - 2)]
    X = np.vstack([cA + 0.2 * rng.standard_normal((n, d)), cB + 2.0 * rng.standard_normal((n, d)),
                   cC + 1.0 * rng.standard_normal((n, d))])
    Y = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca").fit_transform(X)

    def stats(Z):
        parts = [Z[:n], Z[n:2 * n], Z[2 * n:]]
        spread = [float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean())) for p in parts]
        m = [p.mean(0) for p in parts]
        return {"spread_B_over_A": spread[1] / spread[0], "dist_AC_over_AB": float(np.linalg.norm(m[0] - m[2]) /
                                                                                   np.linalg.norm(m[0] - m[1]))}
    return {"original": stats(X), "tsne": stats(Y)}


# ---------------------------------------------- 3. anomaly detection
def anomaly_data(seed: int = 0):
    """Two dense Gaussian clusters (1000 points each) plus 30 global anomalies (far from everything) and 30 local
    anomalies (in the empty gap between the clusters, close to the overall mean)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((1000, 2)) * 0.6 + [-4, 0]
    B = rng.standard_normal((1000, 2)) * 0.6 + [4, 0]
    ang = rng.uniform(0, 2 * np.pi, 30)
    glob = np.column_stack([12 * np.cos(ang), 12 * np.sin(ang)])
    local = rng.uniform([-1.0, -1.0], [1.0, 1.0], (30, 2))
    X = np.vstack([A, B, glob, local])
    kind = np.array(["normal"] * 2000 + ["global"] * 30 + ["local"] * 30)
    return X, kind


def anomaly_experiment(seed: int = 0) -> dict:
    """ROC-AUC (normal versus each anomaly type) of four scores: Mahalanobis to one Gaussian, distance to the nearest
    k-means centre (k = 2), Isolation Forest, One-Class SVM."""
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import roc_auc_score
    from sklearn.svm import OneClassSVM
    X, kind = anomaly_data(seed)
    scores = {"mahalanobis": mahalanobis_scores(X, X.mean(0), np.cov(X.T))}
    _, C, _ = kmeans(X, 2, np.random.default_rng(seed))
    scores["kmeans_distance"] = np.sqrt(((X[:, None] - C[None]) ** 2).sum(-1)).min(1)
    scores["isolation_forest"] = -IsolationForest(n_estimators=200, random_state=seed).fit(X).score_samples(X)
    scores["one_class_svm"] = -OneClassSVM(nu=0.05, gamma=0.5).fit(X).score_samples(X)
    out = {}
    for name, s in scores.items():
        res = {}
        for t in ("global", "local"):
            mask = (kind == "normal") | (kind == t)
            res[t] = float(roc_auc_score(kind[mask] == t, s[mask]))
        out[name] = res
    return out


def chi2_threshold(d: int = 2, q: float = 0.99) -> float:
    from scipy.stats import chi2
    return float(chi2.ppf(q, d))


# ---------------------------------------------- 4. customer segmentation on P01
def p01_features():
    """Numeric features of the P01 customers (log spend, tenure, calls, days since login with the median imputed,
    plan as 0/1/2), standardised; and the churn labels."""
    from aiguide.datasets import PLANS, p01_churn
    rows = p01_churn()
    login = [r["days_since_login"] for r in rows if r["days_since_login"] is not None]
    med = float(np.median(login))
    X = np.array([[np.log(r["monthly_spend"]), r["tenure_months"], r["support_calls_90d"],
                   r["days_since_login"] if r["days_since_login"] is not None else med, PLANS.index(r["plan"])]
                  for r in rows])
    y = np.array([r["churn"] for r in rows])
    return (X - X.mean(0)) / X.std(0, ddof=1), y


def segmentation_experiment(ks=(2, 3, 4, 5, 6), seed: int = 0) -> dict:
    """k-means on P01 for several k: silhouette; the same silhouette when every column is permuted independently (no
    joint structure); stability (mean ARI between runs with different seeds); and churn rate per segment for k = 4."""
    from sklearn.metrics import silhouette_score
    X, y = p01_features()
    rng = np.random.default_rng(seed)
    Xp = np.column_stack([rng.permutation(col) for col in X.T])
    sub = np.random.default_rng(1).choice(len(X), 2000, replace=False)
    rows = []
    for k in ks:
        labs = [kmeans(X, k, np.random.default_rng(s))[0] for s in range(5)]
        stab = float(np.mean([ari(labs[i], labs[j]) for i in range(5) for j in range(i + 1, 5)]))
        lp = kmeans(Xp, k, np.random.default_rng(0))[0]
        rows.append((k, float(silhouette_score(X[sub], labs[0][sub])), float(silhouette_score(Xp[sub], lp[sub])), stab))
    lab4 = kmeans(X, 4, np.random.default_rng(0))[0]
    churn = sorted(((float(y[lab4 == j].mean()), int((lab4 == j).sum())) for j in range(4)), reverse=True)
    return {"rows": rows, "churn_k4": churn, "overall_churn": float(y.mean())}


# ---------------------------------------------- figure coordinates
def silhouette_curve() -> list:
    """Figure: silhouette of k-means against k on 4 planted clusters (3 decimals)."""
    return [(k, round(s, 3)) for k, s in silhouette_experiment()["blobs"]]


def scree_points(m: int = 8) -> list:
    """Figure: the m largest sample eigenvalues of the spiked data (2 decimals)."""
    from numpy.linalg import eigvalsh
    rng = np.random.default_rng(0)
    d, signal = 50, (10.0, 5.0, 2.0)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 3)))
    Z = rng.standard_normal((1000, 3)) * np.sqrt(signal)
    X = Z @ Q.T + rng.standard_normal((1000, d))
    w = eigvalsh(np.cov(X.T))[::-1]
    return [(i + 1, round(float(v), 2)) for i, v in enumerate(w[:m])]
