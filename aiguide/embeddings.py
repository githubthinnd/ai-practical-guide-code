"""Representation learning and embeddings (chapter: Representation Learning and Embeddings).

Every experiment uses data whose answer is known in advance: a corpus generated from four topics (so the
population PMI is exact), data on a known subspace or curve, two views that share a known content factor,
and ratings from a known low-rank matrix. Runs on CPU in seconds. Requires numpy and torch.
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------- listings
def ppmi(C: np.ndarray) -> np.ndarray:
    """Positive PMI of a word-by-context count matrix C."""
    total = C.sum()
    rows = C.sum(axis=1, keepdims=True)
    cols = C.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore"):
        pmi = np.log(C * total / (rows * cols))
    return np.maximum(pmi, 0.0)          # log 0 = -inf becomes 0


def sgns_loss(W, C, w, c, neg):
    """Skip-gram negative-sampling loss for a batch of pairs.

    W, C: word and context vectors (V x d); w, c: ids (B,);
    neg: ids of the sampled negative contexts (B x k).
    """
    pos = (W[w] * C[c]).sum(dim=1)                  # (B,)
    negs = torch.einsum("bd,bkd->bk", W[w], C[neg])  # (B, k)
    pos_term = F.logsigmoid(pos)
    neg_term = F.logsigmoid(-negs).sum(dim=1)
    return -(pos_term + neg_term).mean()


def info_nce(z1, z2, tau: float):
    """InfoNCE for a batch of positive pairs (z1[i], z2[i]).

    Every z2[j] with j != i is a negative for z1[i].
    """
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.T / tau             # cosine / temperature
    labels = torch.arange(len(z1))       # positive is on the diagonal
    return F.cross_entropy(logits, labels)


def als_user(Q: np.ndarray, r: np.ndarray, lam: float):
    """Ridge solution p = argmin ||Q p - r||^2 + lam ||p||^2.

    Q: vectors of the items this user rated; r: the ratings.
    """
    d = Q.shape[1]
    return np.linalg.solve(Q.T @ Q + lam * np.eye(d), Q.T @ r)


def procrustes(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Orthogonal R minimizing ||B R - A|| (aligns B onto A)."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return U @ Vt


# ---------------------------------------------- hand-sized examples
def pmi(count: float, row: float, col: float, total: float) -> float:
    """PMI of one cell of a count table."""
    return math.log(count * total / (row * col))


def cosine(u, v) -> float:
    u, v = np.asarray(u, float), np.asarray(v, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v / (nu * nv)) if nu and nv else 0.0


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def sgns_step(w, c_pos, c_neg, lr: float):
    """Loss, gradient w.r.t. w and updated w for one positive and one negative."""
    w, c_pos, c_neg = (np.asarray(v, float) for v in (w, c_pos, c_neg))
    s_pos, s_neg = float(w @ c_pos), float(w @ c_neg)
    loss = -math.log(sigmoid(s_pos)) - math.log(sigmoid(-s_neg))
    grad = -(1 - sigmoid(s_pos)) * c_pos + sigmoid(s_neg) * c_neg
    return s_pos, s_neg, loss, grad, w - lr * grad


def sgns_optimum(count: float, word_count: float, noise_prob: float, k: int) -> float:
    """Dot product that minimizes the expected SGNS loss for one (w, c) pair."""
    return math.log(count / (k * word_count * noise_prob))


def info_nce_single(cosines, tau: float):
    """Loss and softmax weights for one anchor; cosines[0] is the positive."""
    s = np.asarray(cosines, float) / tau
    p = np.exp(s - s.max())
    p /= p.sum()
    return float(-math.log(p[0])), p


# ---------------------------------------------- synthetic topic corpus
TOPICS = {
    "mạng": ["wifi", "sóng", "chậm", "modem", "mạng"],
    "hóa đơn": ["hóa_đơn", "cước", "phí", "tiền", "thanh_toán"],
    "tài khoản": ["mật_khẩu", "đăng_nhập", "tài_khoản", "khóa", "otp"],
    "giao hàng": ["giao", "đơn_hàng", "shipper", "trễ", "địa_chỉ"],
}
FUNCTION_WORDS = ["tôi", "bị", "không", "đã"]
VOCAB = FUNCTION_WORDS + [w for ws in TOPICS.values() for w in ws]
IDX = {w: i for i, w in enumerate(VOCAB)}
TOPIC_OF = {IDX[w]: t for t, ws in enumerate(TOPICS.values()) for w in ws}
P_FUNCTION, P_MAIN, SENTENCE_LENGTH, WINDOW = 0.5, 0.6, 8, 2


def word_given_topic() -> np.ndarray:
    """P(word | topic) of the generator, shape (topics, vocabulary)."""
    T, V = len(TOPICS), len(VOCAB)
    P = np.zeros((T, V))
    for t in range(T):
        for f in FUNCTION_WORDS:
            P[t, IDX[f]] = P_FUNCTION / len(FUNCTION_WORDS)
        for t2, ws in enumerate(TOPICS.values()):
            share = (P_MAIN if t2 == t else 0.0) + (1 - P_MAIN) / T
            for w in ws:
                P[t, IDX[w]] += (1 - P_FUNCTION) * share / len(ws)
    return P


def population_pmi() -> tuple[np.ndarray, np.ndarray]:
    """Exact PMI of a (word, context) pair taken from two positions of one sentence.

    Words are i.i.d. given the sentence topic, so P(w, c) = sum_t pi_t P(w|t) P(c|t)
    for any two distinct positions and any window.
    """
    P = word_given_topic()
    pi = np.full(len(P), 1 / len(P))
    joint = (P.T * pi) @ P
    marginal = pi @ P
    return np.log(joint / np.outer(marginal, marginal)), marginal


def topic_corpus(n: int, seed: int = 0) -> list[list[str]]:
    """n sentences: topic uniform; each token is a function word with prob 0.5, else a
    content word of the sentence topic with prob 0.6, else of a uniformly random topic."""
    rng = random.Random(seed)
    names = list(TOPICS)
    sentences = []
    for _ in range(n):
        topic = rng.choice(names)
        s = []
        for _ in range(SENTENCE_LENGTH):
            if rng.random() < P_FUNCTION:
                s.append(rng.choice(FUNCTION_WORDS))
            elif rng.random() < P_MAIN:
                s.append(rng.choice(TOPICS[topic]))
            else:
                s.append(rng.choice(TOPICS[rng.choice(names)]))
        sentences.append(s)
    return sentences


def pairs(sentences, window: int = WINDOW) -> np.ndarray:
    """All (word, context) id pairs within the window."""
    out = []
    for s in sentences:
        ids = [IDX[w] for w in s]
        for i, a in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    out.append((a, ids[j]))
    return np.array(out)


def cooccurrence(sentences, window: int = WINDOW) -> np.ndarray:
    C = np.zeros((len(VOCAB), len(VOCAB)))
    np.add.at(C, tuple(pairs(sentences, window).T), 1)
    return C


def svd_embed(M: np.ndarray, d: int) -> np.ndarray:
    U, S, _ = np.linalg.svd(M)
    return U[:, :d] * np.sqrt(S[:d])


def precision_at_k(E: np.ndarray, k: int = 4) -> float:
    """Share of the k nearest neighbours (cosine) of each content word that belong to its topic.
    Ties are broken by vocabulary order; chance level is 4/23."""
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    S = En @ En.T
    hits = 0
    for i in TOPIC_OF:
        order = [j for j in np.argsort(-S[i], kind="stable") if j != i][:k]
        hits += sum(TOPIC_OF.get(j) == TOPIC_OF[i] for j in order)
    return hits / (k * len(TOPIC_OF))


def count_methods(n: int, seed: int) -> dict[str, float]:
    """precision@4 of raw counts, PPMI and rank-4 SVD of PPMI on one corpus."""
    C = cooccurrence(topic_corpus(n, seed))
    M = ppmi(C)
    return {"count": precision_at_k(C), "ppmi": precision_at_k(M), "svd": precision_at_k(svd_embed(M, 4))}


# ---------------------------------------------- skip-gram with negative sampling
def sgns_epochs(n_sentences: int) -> int:
    """Same budget for every corpus size: about 1.56 million pair presentations."""
    return max(3, 60000 // n_sentences)


def train_sgns(sentences, d: int = 8, k: int = 5, alpha: float = 1.0, epochs: int | None = None,
               lr: float = 0.01, batch: int = 256, seed: int = 0):
    """SGNS with Adam and a learning rate decaying linearly to 0. Negatives ~ unigram^alpha.
    Returns word vectors W, context vectors C and the noise distribution."""
    g = torch.Generator().manual_seed(seed)
    P = torch.from_numpy(pairs(sentences))
    V = len(VOCAB)
    noise = torch.bincount(P[:, 0], minlength=V).double() ** alpha
    noise /= noise.sum()
    W = ((torch.rand(V, d, generator=g) - 0.5) / d).requires_grad_()
    C = torch.zeros(V, d, requires_grad=True)
    epochs = epochs or sgns_epochs(len(sentences))
    steps = epochs * math.ceil(len(P) / batch)
    opt = torch.optim.Adam([W, C], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 1 - t / steps)
    for _ in range(epochs):
        perm = torch.randperm(len(P), generator=g)
        for b in range(0, len(P), batch):
            w, c = P[perm[b:b + batch]].T
            neg = torch.multinomial(noise.float(), len(w) * k, replacement=True, generator=g)
            loss = sgns_loss(W, C, w, c, neg.view(len(w), k))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return W.detach().numpy(), C.detach().numpy(), noise.numpy()


def sgns_fidelity(n: int, d: int = 8, k: int = 5, seed: int = 0, alpha: float = 1.0) -> dict[str, float]:
    """Compare W C^T with the population target log P(w,c)/(P(w) P_n(c)) - log k."""
    W, C, noise = train_sgns(topic_corpus(n, seed), d=d, k=k, alpha=alpha, seed=seed)
    pmi_true, marginal = population_pmi()
    noise_pop = marginal ** alpha / (marginal ** alpha).sum()
    target = pmi_true + np.log(marginal / noise_pop)[None, :] - math.log(k)
    dot = W @ C.T
    err = np.abs(dot - target)
    return {"mae": float(err.mean()), "max": float(err.max()),
            "corr": float(np.corrcoef(dot.ravel(), target.ravel())[0, 1]),
            "p4": precision_at_k(W), "same": float(dot[IDX["wifi"], IDX["sóng"]]),
            "cross": float(dot[IDX["wifi"], IDX["cước"]]), "func": float(dot[IDX["tôi"], IDX["wifi"]])}


# ---------------------------------------------- autoencoders
def lowrank_data(n: int = 2000, D: int = 10, scales=(3.0, 2.0), noise: float = 0.3, seed: int = 0):
    """Points on a random 2-D subspace of R^D plus isotropic noise; returns X and the basis U."""
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(D, len(scales), generator=g))
    Z = torch.randn(n, len(scales), generator=g) * torch.tensor(scales)
    return Z @ U.T + noise * torch.randn(n, D, generator=g), U


def pca_error(X: torch.Tensor, d: int) -> tuple[float, torch.Tensor]:
    """Mean squared reconstruction error of the best rank-d projection = sum of discarded eigenvalues."""
    Xc = X - X.mean(0)
    ev = torch.linalg.eigvalsh(Xc.T @ Xc / len(X)).flip(0)
    return ev[d:].sum().item(), ev


def train_autoencoder(X: torch.Tensor, d: int, hidden: int | None = None, epochs: int = 3000,
                      lr: float = 0.01, seed: int = 0):
    """Linear (hidden=None) or tanh autoencoder trained full-batch on squared error."""
    torch.manual_seed(seed)
    D = X.shape[1]
    if hidden is None:
        enc, dec = nn.Linear(D, d), nn.Linear(d, D)
    else:
        enc = nn.Sequential(nn.Linear(D, hidden), nn.Tanh(), nn.Linear(hidden, d))
        dec = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, D))
    model = nn.Sequential(enc, dec)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        loss = ((model(X) - X) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss = ((model(X) - X) ** 2).sum(1).mean().item()
    return enc, dec, loss


def principal_angles(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Principal angles in degrees between the column spaces of A and B."""
    Qa, _ = torch.linalg.qr(A)
    Qb, _ = torch.linalg.qr(B)
    return torch.rad2deg(torch.acos(torch.linalg.svdvals(Qa.T @ Qb).clamp(max=1.0)))


def linear_ae_vs_pca(seed: int = 0) -> dict:
    X, U = lowrank_data(seed=seed)
    err, ev = pca_error(X, 2)
    _, dec, loss = train_autoencoder(X, 2, seed=seed)
    Wd = dec.weight.detach()
    Xc = X - X.mean(0)
    top = torch.linalg.eigh(Xc.T @ Xc / len(X))[1][:, -2:]
    return {"eigenvalues": ev, "pca": err, "ae": loss, "angles": principal_angles(Wd, top),
            "gram": Wd.T @ Wd}


def parabola(n: int = 2000, noise: float = 0.02, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, generator=g) * 2 - 1
    return torch.stack([x, x ** 2], 1) + noise * torch.randn(n, 2, generator=g)


def curve_autoencoders(seeds=(0, 1, 2)) -> dict:
    P = parabola()
    return {"pca": pca_error(P, 1)[0], "linear": train_autoencoder(P, 1)[2],
            "tanh": [train_autoencoder(P, 1, hidden=32, seed=s)[2] for s in seeds]}


# ---------------------------------------------- contrastive learning
def two_views(n: int, gen: torch.Generator, style_sd: float = 2.0, jitter: float = 0.1):
    """x = (content, style) in R^4. Both views share the content (plus jitter); style is redrawn."""
    c = torch.randn(n, 2, generator=gen)
    views = [torch.cat([c + jitter * torch.randn(n, 2, generator=gen),
                        style_sd * torch.randn(n, 2, generator=gen)], 1) for _ in range(2)]
    return views[0], views[1], c


def train_contrastive(steps: int = 2000, batch: int = 256, tau: float = 0.1, seed: int = 0):
    """Linear encoder R^4 -> R^2 trained with InfoNCE on fresh pairs of views."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    enc = nn.Linear(4, 2, bias=False)
    opt = torch.optim.Adam(enc.parameters(), lr=0.01)
    for _ in range(steps):
        x1, x2, _ = two_views(batch, g)
        loss = info_nce(enc(x1), enc(x2), tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return enc.weight.detach()


def content_share(W: torch.Tensor) -> float:
    """Fraction of the squared weight norm placed on the two content coordinates."""
    return (W[:, :2].pow(2).sum() / W.pow(2).sum()).item()


def pca_vs_contrastive(seed: int = 123) -> dict:
    """Content share and linear-probe accuracy (label: sign of the first content coordinate)."""
    from sklearn.linear_model import LogisticRegression
    g = torch.Generator().manual_seed(seed)
    x, _, c = two_views(4000, g)
    Xc = x - x.mean(0)
    evals, evecs = torch.linalg.eigh(Xc.T @ Xc / len(x))
    encoders = {"pca": evecs[:, -2:].T, "contrastive": train_contrastive(), "raw": torch.eye(4)}
    y = (c[:, 0] > 0).long().numpy()
    out = {"eigenvalues": evals}
    for name, W in encoders.items():
        Z = (x @ W.T).numpy()
        acc = LogisticRegression().fit(Z[:3000], y[:3000]).score(Z[3000:], y[3000:])
        out[name] = (content_share(W), acc)
    return out


def gaussian_infonce(mi: float, N: int, dim: int = 10, batches: int = 20, seed: int = 0):
    """InfoNCE estimate log N - L with the optimal critic log p(y|x)/p(y).

    x, y in R^dim are standard normal with correlation rho per coordinate, chosen so that
    the true mutual information I(x; y) = -dim/2 log(1 - rho^2) equals `mi` (nats).
    Returns the mean estimate and its standard error over batches.
    """
    rho2 = 1 - math.exp(-2 * mi / dim)
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(batches):
        x = rng.standard_normal((N, dim))
        y = math.sqrt(rho2) * x + math.sqrt(1 - rho2) * rng.standard_normal((N, dim))
        sq = (y ** 2).sum(1)[None, :] + rho2 * (x ** 2).sum(1)[:, None] - 2 * math.sqrt(rho2) * x @ y.T
        f = -sq / (2 * (1 - rho2)) + (y ** 2).sum(1)[None, :] / 2 - dim / 2 * math.log(1 - rho2)
        lse = np.logaddexp.reduce(f, axis=1)
        est.append(math.log(N) - float(np.mean(lse - np.diag(f))))
    return float(np.mean(est)), float(np.std(est) / math.sqrt(batches))


INFONCE_MI = (0.5, 1, 2, 3, 4, 5, 6, 8, 10)
INFONCE_N = (16, 128, 1024)


def infonce_curve(N: int) -> list[float]:
    """Figure coordinates: InfoNCE estimate (3 decimals) for each true MI in INFONCE_MI."""
    return [round(gaussian_infonce(mi, N, batches=20 if N < 1024 else 5)[0], 3) for mi in INFONCE_MI]


# ---------------------------------------------- users, items and documents
def ratings(n_users: int = 300, n_items: int = 200, rank: int = 3, noise: float = 0.5,
            observed: float = 0.1, seed: int = 0):
    """Ratings = U V^T + noise; returns ratings, noiseless truth, train mask, test mask."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n_users, rank))
    V = rng.standard_normal((n_items, rank))
    truth = U @ V.T
    R = truth + noise * rng.standard_normal(truth.shape)
    train = rng.random(R.shape) < observed
    test = (~train) & (rng.random(R.shape) < 0.1)
    return R, truth, train, test


def als(R: np.ndarray, mask: np.ndarray, d: int, lam: float, iters: int = 30, seed: int = 0):
    """Alternating least squares on the observed entries."""
    rng = np.random.default_rng(seed)
    P = 0.1 * rng.standard_normal((R.shape[0], d))
    Q = 0.1 * rng.standard_normal((R.shape[1], d))
    for _ in range(iters):
        for u in range(R.shape[0]):
            P[u] = als_user(Q[mask[u]], R[u, mask[u]], lam)
        for i in range(R.shape[1]):
            Q[i] = als_user(P[mask[:, i]], R[mask[:, i], i], lam)
    return P, Q


def rmse(A: np.ndarray, B: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sqrt(((A - B)[mask] ** 2).mean()))


MF_CONFIGS = ((3, 1.0), (20, 0.01), (20, 10.0))


def mf_experiment(observed: float) -> dict:
    """Test RMSE of the mean, of the noiseless truth (the floor) and of ALS for each (d, lambda)."""
    R, truth, train, test = ratings(observed=observed)
    out = {"mean": rmse(np.full_like(R, R[train].mean()), R, test), "oracle": rmse(truth, R, test)}
    for d, lam in MF_CONFIGS:
        P, Q = als(R, train, d, lam)
        out[(d, lam)] = (rmse(P @ Q.T, R, train), rmse(P @ Q.T, R, test))
    return out


def short_docs(n: int, seed: int, length: int = 3) -> list[tuple[int, list[str]]]:
    """Documents of content words only, drawn like the corpus: (topic id, words)."""
    rng = random.Random(seed)
    names = list(TOPICS)
    docs = []
    for _ in range(n):
        t = rng.randrange(len(names))
        ws = [rng.choice(TOPICS[names[t if rng.random() < P_MAIN else rng.randrange(len(names))]])
              for _ in range(length)]
        docs.append((t, ws))
    return docs


def mean_embedding(W: np.ndarray, words) -> np.ndarray:
    return W[[IDX[w] for w in words]].mean(0)


def disjoint_pair_auc(W: np.ndarray, docs) -> dict:
    """Over document pairs sharing no word (TF-IDF cosine is 0 for all of them): AUC of the
    mean-embedding cosine for separating same-topic from different-topic pairs."""
    E = np.array([mean_embedding(W, ws) for _, ws in docs])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    same, diff = [], []
    for a in range(len(docs)):
        for b in range(a + 1, len(docs)):
            if set(docs[a][1]) & set(docs[b][1]):
                continue
            (same if docs[a][0] == docs[b][0] else diff).append(float(E[a] @ E[b]))
    same, diff = np.array(same), np.sort(np.array(diff))
    less = np.searchsorted(diff, same, side="left")
    equal = np.searchsorted(diff, same, side="right") - less
    auc = float((less + 0.5 * equal).sum() / (len(same) * len(diff)))
    return {"n_same": len(same), "n_diff": len(diff), "auc": auc,
            "cos_same": float(same.mean()), "cos_diff": float(diff.mean())}


# ---------------------------------------------- evaluation
def bayes_accuracy(docs) -> float:
    """Accuracy of the true posterior argmax_t P(t | words): the ceiling for topic classification."""
    logP = np.log(word_given_topic())
    hits = sum(int(np.argmax(logP[:, [IDX[w] for w in ws]].sum(1)) == t) for t, ws in docs)
    return hits / len(docs)


def dimension_sweep(dims=(2, 3, 4, 8, 16), seeds=(0, 1, 2), n: int = 2000) -> dict:
    """Intrinsic (fidelity to PMI - log 5, precision@4) and extrinsic (topic accuracy of a logistic
    regression on mean embeddings) quality versus d. Returns mean and std over seeds."""
    from sklearn.linear_model import LogisticRegression
    pmi_true, _ = population_pmi()
    target = pmi_true - math.log(5)
    sentences = topic_corpus(n, 0)
    train, test = short_docs(400, 1), short_docs(10000, 2)
    out = {}
    for d in dims:
        rows = []
        for seed in seeds:
            W, C, _ = train_sgns(sentences, d=d, k=5, epochs=10, seed=seed)
            Xtr = np.array([mean_embedding(W, ws) for _, ws in train])
            Xte = np.array([mean_embedding(W, ws) for _, ws in test])
            clf = LogisticRegression(max_iter=2000).fit(Xtr, [t for t, _ in train])
            rows.append((np.corrcoef((W @ C.T).ravel(), target.ravel())[0, 1], precision_at_k(W),
                         clf.score(Xte, [t for t, _ in test])))
        out[d] = (np.mean(rows, 0), np.std(rows, 0))
    return out


def unit_rows(A: np.ndarray) -> np.ndarray:
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def two_runs(n: int = 2000, d: int = 8) -> dict:
    """Same corpus, two seeds: coordinates disagree, cosine structure agrees, Procrustes aligns."""
    sentences = topic_corpus(n, 0)
    W0 = train_sgns(sentences, d=d, epochs=10, seed=0)[0]
    W1 = train_sgns(sentences, d=d, epochs=10, seed=1)[0]
    S0, S1 = unit_rows(W0) @ unit_rows(W0).T, unit_rows(W1) @ unit_rows(W1).T
    iu = np.triu_indices(len(VOCAB), 1)
    R = procrustes(W0, W1)
    return {"coordinate": float(np.mean(np.sum(unit_rows(W0) * unit_rows(W1), 1))),
            "relational": float(np.corrcoef(S0[iu], S1[iu])[0, 1]),
            "aligned": float(np.mean(np.sum(unit_rows(W1 @ R) * unit_rows(W0), 1)))}
