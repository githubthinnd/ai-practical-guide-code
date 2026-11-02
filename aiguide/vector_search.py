"""Vector search (chapter: Vector Search and Vector Databases).

Exact search gives the ground truth, so every approximate method is measured against a known answer: recall@10
against the exact top 10, the number of distance computations (machine independent), and bytes per vector.
Data: 10000 vectors in 32 dimensions drawn around 50 cluster centers. Requires numpy only.
"""
import heapq
import math
import random

import numpy as np


# ---------------------------------------------- listings
def exact_search(X, Q, k=10):
    """Exact k nearest neighbours (squared L2) for every query.
    ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2: one matrix product."""
    D = ((Q ** 2).sum(1)[:, None] - 2 * Q @ X.T
         + (X ** 2).sum(1)[None, :])
    return np.argsort(D, axis=1)[:, :k]


def ivf_search(q, centroids, lists, X, k, nprobe):
    """Scan only the nprobe lists whose centroid is closest to q.
    Returns ids and the number of distance computations."""
    dc = ((centroids - q) ** 2).sum(1)
    probe = np.argsort(dc)[:nprobe]
    ids = np.concatenate([lists[j] for j in probe])
    d = ((X[ids] - q) ** 2).sum(1)
    return ids[np.argsort(d)[:k]], len(centroids) + len(ids)


def pq_adc(q, codebooks, codes):
    """Asymmetric distance: exact query, quantized database.
    codebooks[i]: (256, d/m) centroids of subspace i;
    codes: (N, m) centroid index per subspace."""
    m, ds = len(codebooks), len(q) // len(codebooks)
    tables = np.stack([((codebooks[i] - q[i * ds:(i + 1) * ds])
                        ** 2).sum(1) for i in range(m)])
    return tables[np.arange(m)[None, :], codes].sum(1)


def greedy_layer_search(q, entry, ef, neighbours, dist):
    """Best-first search on one graph layer: keep the ef closest
    nodes found so far; stop when no candidate can improve them."""
    visited = set(entry)
    cand = [(dist(e, q), e) for e in entry]
    heapq.heapify(cand)
    best = [(-d, e) for d, e in cand]
    heapq.heapify(best)
    while cand:
        d, c = heapq.heappop(cand)
        if len(best) >= ef and d > -best[0][0]:
            break
        for n in neighbours.get(c, ()):
            if n not in visited:
                visited.add(n)
                dn = dist(n, q)
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(cand, (dn, n))
                    heapq.heappush(best, (-dn, n))
                    if len(best) > ef:
                        heapq.heappop(best)
    return sorted((-d, e) for d, e in best)


# ---------------------------------------------- data and metrics
def clustered_data(n: int = 10000, d: int = 32, clusters: int = 50, n_queries: int = 200, seed: int = 0):
    """Vectors around unit-norm cluster centers; returns base, queries, base labels, query labels."""
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((clusters, d))
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    labels = rng.integers(0, clusters, n + n_queries)
    X = (C[labels] + 1.05 * rng.standard_normal((n + n_queries, d)) / math.sqrt(d)).astype(np.float32)
    return X[:n], X[n:], labels[:n], labels[n:]


def recall_at_k(found, truth) -> float:
    """Mean |found & truth| / |truth| over queries."""
    return float(np.mean([len(set(map(int, a)) & set(map(int, b))) / len(b) for a, b in zip(found, truth)]))


def relative_contrast(X, Q) -> float:
    """Mean over queries of (d_max - d_min) / d_min (Euclidean)."""
    out = []
    for q in Q:
        dd = np.sqrt(((X - q) ** 2).sum(1))
        out.append((dd.max() - dd.min()) / dd.min())
    return float(np.mean(out))


def concentration(dims=(2, 10, 100, 1000), n: int = 10000, n_queries: int = 50, seed: int = 0) -> dict:
    """Relative contrast of uniform data on [0, 1]^d, and of the chapter's clustered data."""
    rng = np.random.default_rng(seed)
    out = {d: relative_contrast(rng.random((n, d)), rng.random((n_queries, d))) for d in dims}
    X, Q, _, _ = clustered_data()
    out["clustered"] = relative_contrast(X, Q[:n_queries])
    return out


# ---------------------------------------------- IVF
def kmeans(X, k: int, iters: int = 20, seed: int = 0):
    """Lloyd's algorithm from k random points; returns centroids and assignments."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()

    def assign():
        return np.argmin((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None], 1)

    for _ in range(iters):
        a = assign()
        for j in range(k):
            members = a == j
            if members.any():
                C[j] = X[members].mean(0)
    return C, assign()


class IVF:
    def __init__(self, X, nlist: int = 100, train=None, seed: int = 0):
        """Centroids from `train` (default X); every vector of X goes to the list of its nearest centroid."""
        self.X = X
        self.C, _ = kmeans(X if train is None else train, nlist, seed=seed)
        a = np.argmin((X ** 2).sum(1)[:, None] - 2 * X @ self.C.T + (self.C ** 2).sum(1)[None], 1)
        self.lists = [np.where(a == j)[0] for j in range(nlist)]

    def search(self, q, k, nprobe):
        return ivf_search(q, self.C, self.lists, self.X, k, nprobe)


def ivf_sweep(nprobes=(1, 2, 4, 8, 16), nlist: int = 100) -> dict:
    X, Q, _, _ = clustered_data()
    G = exact_search(X, Q)
    ivf = IVF(X, nlist)
    out = {}
    for p in nprobes:
        res = [ivf.search(q, 10, p) for q in Q]
        out[p] = (recall_at_k([r[0] for r in res], G), float(np.mean([r[1] for r in res])))
    return out


# ---------------------------------------------- product quantization
class PQ:
    def __init__(self, X, m: int, ks: int = 256, seed: int = 0):
        """m subspaces of d/m dimensions, ks centroids each (8-bit codes when ks = 256)."""
        ds = X.shape[1] // m
        self.codebooks, codes = [], []
        for i in range(m):
            C, a = kmeans(X[:, i * ds:(i + 1) * ds], ks, iters=15, seed=seed + i)
            self.codebooks.append(C)
            codes.append(a)
        self.codes = np.stack(codes, 1)

    def distances(self, q):
        return pq_adc(q, self.codebooks, self.codes)


def pq_sweep(ms=(4, 8, 16), rerank: int = 100) -> dict:
    """recall@10 of PQ alone and after re-ranking the top `rerank` with exact distances."""
    X, Q, _, _ = clustered_data()
    G = exact_search(X, Q)
    out = {}
    for m in ms:
        pq = PQ(X, m)
        ranked = [np.argsort(pq.distances(q), kind="stable") for q in Q]
        plain = [r[:10] for r in ranked]
        reranked = [r[:rerank][np.argsort(((X[r[:rerank]] - q) ** 2).sum(1))[:10]] for r, q in zip(ranked, Q)]
        out[m] = (recall_at_k(plain, G), recall_at_k(reranked, G))
    return out


# ---------------------------------------------- HNSW
class HNSW:
    """Hierarchical navigable small world graph. Level ~ floor(-ln U * mL) with mL = 1/ln M; at most M links per
    node on upper layers and 2M on layer 0; neighbours chosen as the M closest found (simple selection)."""

    def __init__(self, X, M: int = 16, ef_construction: int = 100, seed: int = 0):
        self.X, self.M, self.mL = X, M, 1 / math.log(M)
        self.rng = random.Random(seed)
        self.layers, self.entry, self.top = [], None, -1
        self.count = 0
        for i in range(len(X)):
            self._insert(i, ef_construction)
        self.build_distances = self.count

    def _dist(self, i, q):
        self.count += 1
        v = self.X[i] - q
        return float(v @ v)

    def _insert(self, i, efc):
        level = int(-math.log(1 - self.rng.random()) * self.mL)
        while len(self.layers) <= level:
            self.layers.append({})
        for l in range(level + 1):
            self.layers[l][i] = []
        if self.entry is None:
            self.entry, self.top = i, level
            return
        q, ep = self.X[i], [self.entry]
        for l in range(self.top, level, -1):
            ep = [greedy_layer_search(q, ep, 1, self.layers[l], self._dist)[0][1]]
        for l in range(min(level, self.top), -1, -1):
            found = greedy_layer_search(q, ep, efc, self.layers[l], self._dist)
            cap = 2 * self.M if l == 0 else self.M
            self.layers[l][i] = [e for _, e in found[:self.M]]
            for n in self.layers[l][i]:
                links = self.layers[l][n]
                links.append(i)
                if len(links) > cap:
                    d = [float(((self.X[x] - self.X[n]) ** 2).sum()) for x in links]
                    self.layers[l][n] = [links[j] for j in np.argsort(d)[:cap]]
            ep = [e for _, e in found]
        if level > self.top:
            self.entry, self.top = i, level

    def search(self, q, k: int, ef: int):
        """Greedy descent through the upper layers, then best-first search with ef on layer 0."""
        self.count = 0
        ep = [self.entry]
        for l in range(self.top, 0, -1):
            ep = [greedy_layer_search(q, ep, 1, self.layers[l], self._dist)[0][1]]
        found = greedy_layer_search(q, ep, max(ef, k), self.layers[0], self._dist)
        return [e for _, e in found[:k]], self.count

    def layer_sizes(self) -> list[int]:
        return [len(layer) for layer in self.layers]

    def links(self) -> int:
        return sum(len(v) for layer in self.layers for v in layer.values())


def hnsw_sweep(efs=(10, 20, 40, 80, 160), M: int = 16) -> dict:
    X, Q, _, _ = clustered_data()
    G = exact_search(X, Q)
    h = HNSW(X, M=M)
    out = {"layers": h.layer_sizes(), "links": h.links(), "build_distances": h.build_distances}
    for ef in efs:
        res = [h.search(q, 10, ef) for q in Q]
        out[ef] = (recall_at_k([r[0] for r in res], G), float(np.mean([r[1] for r in res])))
    return out


# ---------------------------------------------- filters and index updates
def filtering(selectivities=(0.5, 0.1, 0.01), candidates: int = 100, M: int = 16) -> dict:
    """Post-filtering (HNSW top-100, then drop disallowed) versus exact pre-filtering, for an attribute that admits a
    fraction s of the vectors. Ground truth: exact top 10 among allowed vectors."""
    X, Q, _, _ = clustered_data()
    h = HNSW(X, M=M)
    attr = np.random.default_rng(1).random(len(X))
    out = {}
    for s in selectivities:
        allowed = attr < s
        idx = np.where(allowed)[0]
        truth = [idx[np.argsort(((X[idx] - q) ** 2).sum(1))[:10]] for q in Q]
        post = []
        for q in Q:
            cand, _ = h.search(q, candidates, candidates)
            post.append([c for c in cand if allowed[c]][:10])
        out[s] = {"allowed": int(len(idx)), "post_recall": recall_at_k(post, truth),
                  "returned": float(np.mean([len(p) for p in post])), "pre_distances": int(len(idx))}
    return out


def drift(nprobes=(4, 8), old_topics: int = 40, nlist: int = 100) -> dict:
    """IVF centroids trained when only topics 0..old_topics-1 existed, then all data indexed (stale), versus
    centroids retrained on all data. recall@10 for queries on old and on new topics."""
    X, Q, lab, qlab = clustered_data()
    G = exact_search(X, Q)
    stale = IVF(X, nlist, train=X[lab < old_topics])
    fresh = IVF(X, nlist)
    new = qlab >= old_topics
    out = {"new_queries": int(new.sum()), "max_list": (max(map(len, stale.lists)), max(map(len, fresh.lists)))}
    for p in nprobes:
        for name, ix in (("stale", stale), ("retrained", fresh)):
            res = [ix.search(q, 10, p) for q in Q]
            pick = lambda mask: (recall_at_k([r[0] for r, m in zip(res, mask) if m],
                                             [g for g, m in zip(G, mask) if m]))
            out[(name, p)] = (pick(~new), pick(new), float(np.mean([r[1] for r in res])))
    return out


# ---------------------------------------------- capacity
def index_bytes(n: int, d: int, M: int = 32, pq_m: int | None = None, bytes_per_float: int = 4) -> dict:
    """Leading-order memory: raw vectors, HNSW links (2M on layer 0, int32 ids, upper layers about 1/M of that),
    and PQ codes (one byte per subspace) with float32 codebooks of 256 centroids."""
    raw = n * d * bytes_per_float
    links = n * 2 * M * 4 * (1 + 1 / (2 * M - 2))     # layer 0 + geometric upper layers (M links, 1/M of nodes)
    out = {"raw": raw, "hnsw_links": links}
    if pq_m:
        out["pq_codes"] = n * pq_m
        out["pq_codebooks"] = pq_m * 256 * (d // pq_m) * 4
    return out
