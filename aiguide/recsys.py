"""Recommender systems and ranking (chapter: Recommender Systems and Ranking).

Every experiment uses a world whose true preferences are known: users and items with latent vectors and item popularity,
ratings observed with rating-dependent probabilities, implicit interactions, item features that determine the item
vectors, a logging policy with known propensities, and a closed feedback loop. So the true item ranking, the oracle
recall, the true value of a policy and the true utility are computable. Requires numpy (and torch for the two-tower
model).
"""
import math

import numpy as np


# ---------------------------------------------- listings
def ips_mean(values, propensity):
    """Mean over the whole population from a biased sample,
    weighting each observation by 1 / P(observed)."""
    w = 1.0 / np.asarray(propensity)
    return float(np.sum(w * np.asarray(values)) / np.sum(w))


def wals_user(Q, items, counts, alpha, lam):
    """Implicit ALS: vector of one user (Hu, Koren, Volinsky).

    Q: item vectors (I x d); items, counts: what the user
    interacted with and how often; every other item has
    preference 0 and confidence 1."""
    c = 1.0 + alpha * np.asarray(counts, dtype=float)
    Qu = Q[items]
    A = Q.T @ Q + Qu.T @ ((c - 1)[:, None] * Qu)
    A += lam * np.eye(Q.shape[1])
    return np.linalg.solve(A, Qu.T @ c)


def in_batch_loss(u, v, log_q):
    """Two-tower softmax over the batch's items, with logQ
    correction for how often each item appears as a negative.

    u, v: (B, d) user and item embeddings of B positive pairs;
    log_q: (B,) log sampling probability of each item."""
    import torch
    import torch.nn.functional as F
    logits = u @ v.T - log_q[None, :]
    return F.cross_entropy(logits, torch.arange(len(u)))


def ips_value(logged_actions, rewards, logging_prob, target_actions):
    """Off-policy estimate of a deterministic target policy's
    mean reward from logs of another policy (IPS and SNIPS)."""
    match = (np.asarray(logged_actions) == np.asarray(target_actions))
    w = match / np.asarray(logging_prob)
    r = np.asarray(rewards)
    return float(np.mean(w * r)), float(np.sum(w * r) / np.sum(w))


# ---------------------------------------------- section 1: ratings missing not at random
OBS_PROB = {1: 0.01, 2: 0.02, 3: 0.04, 4: 0.08, 5: 0.16}   # P(observed | rating): people rate what they like


def mnar_experiment(n_users: int = 4000, n_items: int = 200, seed: int = 0) -> dict:
    """True ratings 1..5 for every user-item pair from item quality plus user noise; each rating is observed with a
    probability that grows with the rating. Compare the true mean rating, the naive mean of observed ratings and the IPS
    mean, overall and as an item ranking (Spearman correlation with the true item means)."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(0, 0.8, n_items)
    latent = quality[None, :] + rng.normal(0, 1.0, (n_users, n_items))
    R = np.clip(np.round(3 + latent), 1, 5).astype(int)
    p = np.vectorize(OBS_PROB.get)(R)
    obs = rng.random(R.shape) < p
    true_item = R.mean(0)
    naive_item = np.array([R[obs[:, i], i].mean() for i in range(n_items)])
    ips_item = np.array([ips_mean(R[obs[:, i], i], p[obs[:, i], i]) for i in range(n_items)])

    def spearman(a, b):
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        return float(np.corrcoef(ra, rb)[0, 1])
    dist_true = np.bincount(R.ravel(), minlength=6)[1:] / R.size
    dist_obs = np.bincount(R[obs], minlength=6)[1:] / obs.sum()
    return {"density": float(obs.mean()), "true_mean": float(R.mean()), "naive_mean": float(R[obs].mean()),
            "ips_mean": ips_mean(R[obs], p[obs]), "closed_naive": float(np.sum(np.arange(1, 6) * dist_true *
                                                                                 np.array(list(OBS_PROB.values())))
                                                                          / np.sum(dist_true * np.array(list(OBS_PROB.values()))))
            , "dist_true": dist_true.tolist(), "dist_obs": dist_obs.tolist(),
            "spearman_naive": spearman(naive_item, true_item), "spearman_ips": spearman(ips_item, true_item),
            "mae_naive": float(np.abs(naive_item - true_item).mean()), "mae_ips": float(np.abs(ips_item - true_item).mean())}


# ---------------------------------------------- shared world for sections 2-4
def make_world(n_users: int = 1000, n_items: int = 500, d: int = 4, n_feat: int = 8, density: float = 0.02,
               pop_scale: float = 1.0, seed: int = 0) -> dict:
    """Users and items with latent vectors; item vectors are a linear function of observed item features plus noise;
    item popularity b_i. Interaction probability sigmoid(p_u . q_i + b_i - c) with c set for the requested density."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 1, (n_users, d))
    X = rng.normal(0, 1, (n_items, n_feat))
    W = rng.normal(0, 1 / math.sqrt(n_feat), (n_feat, d))
    Q = X @ W + rng.normal(0, 0.2, (n_items, d))
    b = pop_scale * rng.normal(0, 1, n_items)
    S = P @ Q.T + b[None, :]
    lo, hi = -20.0, 20.0
    for _ in range(60):                                   # find the offset giving the requested density
        c = (lo + hi) / 2
        dens = (1 / (1 + np.exp(-(S - c)))).mean()
        lo, hi = (c, hi) if dens > density else (lo, c)
    prob = 1 / (1 + np.exp(-(S - c)))
    Y = rng.random(prob.shape) < prob
    return {"P": P, "Q": Q, "X": X, "b": b, "S": S, "prob": prob, "Y": Y}


def split(Y, test_share: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed + 1)
    test = Y & (rng.random(Y.shape) < test_share)
    return Y & ~test, test


def recall_at_k(scores, train, test, k: int = 10) -> float:
    """Recall@k over users with at least one test item; training items are excluded from the ranking."""
    s = np.where(train, -np.inf, scores)
    top = np.argpartition(-s, k, axis=1)[:, :k]
    hit = np.take_along_axis(test, top, axis=1).sum(1)
    n = test.sum(1)
    m = n > 0
    return float((hit[m] / np.minimum(n[m], k)).mean())


def implicit_als(train, d: int = 8, alpha: float = 20.0, lam: float = 1.0, iters: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    U, I = train.shape
    P = rng.normal(0, 0.1, (U, d))
    Q = rng.normal(0, 0.1, (I, d))
    for _ in range(iters):
        for u in range(U):
            items = np.flatnonzero(train[u])
            P[u] = wals_user(Q, items, np.ones(len(items)), alpha, lam)
        for i in range(I):
            users = np.flatnonzero(train[:, i])
            Q[i] = wals_user(P, users, np.ones(len(users)), alpha, lam)
    return P, Q


def item_knn_scores(train, k_neighbors: int = 50):
    Yf = train.astype(float)
    norm = np.sqrt(Yf.sum(0)) + 1e-9
    sim = (Yf.T @ Yf) / norm[:, None] / norm[None, :]
    np.fill_diagonal(sim, 0)
    thresh = -np.sort(-sim, axis=1)[:, k_neighbors - 1:k_neighbors]
    sim = np.where(sim >= thresh, sim, 0)
    return Yf @ sim


def implicit_experiment(seed: int = 0) -> dict:
    """recall@10 of popularity, item-kNN, implicit ALS and the oracle (true affinity) on held-out interactions."""
    w = make_world(seed=seed)
    train, test = split(w["Y"], seed=seed)
    pop = np.tile(train.sum(0).astype(float), (train.shape[0], 1))
    P, Q = implicit_als(train, seed=seed)
    return {"density": float(w["Y"].mean()), "popularity": recall_at_k(pop, train, test),
            "item_knn": recall_at_k(item_knn_scores(train), train, test), "implicit_als": recall_at_k(P @ Q.T, train, test),
            "oracle": recall_at_k(w["S"], train, test), "random": recall_at_k(np.random.default_rng(seed).random(train.shape),
                                                                              train, test)}


# ---------------------------------------------- section 3: two towers, logQ correction, cold start
def two_tower_experiment(steps: int = 3000, batch: int = 256, d: int = 8, lr: float = 0.02, cold_share: float = 0.2,
                         seed: int = 0) -> dict:
    """User tower: one embedding per user. Item tower: linear map of item features (so it also works for items never
    seen in training). Trained with in_batch_loss on interaction pairs, with and without logQ correction. Cold items
    (cold_share of the catalogue) have no training interactions. Reports recall@10 on warm test interactions, recall@10
    restricted to cold items, and the mean popularity percentile of the top-10 recommendations."""
    import torch
    from aiguide.generative import one_thread
    w = make_world(seed=seed, pop_scale=1.5)
    Y = w["Y"]
    U, I = Y.shape
    rng = np.random.default_rng(seed + 2)
    cold = rng.random(I) < cold_share
    train, test = split(Y, seed=seed)
    train = train & ~cold[None, :]
    pairs = np.argwhere(train)
    freq = train.sum(0) / len(pairs)
    pop_rank = train.sum(0).argsort().argsort() / (I - 1)          # popularity percentile in the training data
    X = torch.tensor(w["X"], dtype=torch.float32)
    out = {"density": float(Y.mean()), "cold_items": int(cold.sum())}
    with one_thread():
        for corrected in (False, True):
            torch.manual_seed(seed)
            user_emb = torch.nn.Embedding(U, d)
            torch.nn.init.normal_(user_emb.weight, 0, 0.1)
            item_tower = torch.nn.Linear(X.shape[1], d)
            item_bias = torch.nn.Embedding(I, 1)                  # learned only for items seen in training
            torch.nn.init.zeros_(item_bias.weight)
            ones = torch.ones(batch, 1)
            params = list(user_emb.parameters()) + list(item_tower.parameters()) + list(item_bias.parameters())
            opt = torch.optim.Adam(params, lr=lr)
            g = np.random.default_rng(seed + 3)
            for _ in range(steps):
                idx = g.integers(0, len(pairs), batch)
                us, its = pairs[idx, 0], pairs[idx, 1]
                log_q = torch.tensor(np.log(freq[its]) if corrected else np.zeros(batch), dtype=torch.float32)
                u_vec = torch.cat([user_emb(torch.tensor(us)), ones], 1)       # bias enters as u . v with u_d+1 = 1
                v_vec = torch.cat([item_tower(X[its]), item_bias(torch.tensor(its))], 1)
                loss = in_batch_loss(u_vec, v_vec, log_q)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                scores = (user_emb.weight @ item_tower(X).T + item_bias.weight.T).numpy()
            warm_test = test & ~cold[None, :]
            s_warm = np.where(cold[None, :], -np.inf, scores)
            s_cold = np.where(cold[None, :], scores, -np.inf)
            top = np.argpartition(-np.where(train, -np.inf, s_warm), 10, axis=1)[:, :10]
            key = "logq" if corrected else "plain"
            out[key] = {"recall_warm": recall_at_k(s_warm, train, warm_test),
                        "recall_cold": recall_at_k(s_cold, np.zeros_like(train), Y & cold[None, :]),
                        "pop_percentile": float(pop_rank[top].mean())}
    s_or = np.where(cold[None, :] | train, -np.inf, w["S"])
    out["oracle_pop_percentile"] = float(pop_rank[np.argpartition(-s_or, 10, axis=1)[:, :10]].mean())
    out["oracle_warm"] = recall_at_k(np.where(cold[None, :], -np.inf, w["S"]), train, test & ~cold[None, :])
    out["oracle_cold"] = recall_at_k(np.where(cold[None, :], w["S"], -np.inf), np.zeros_like(train), Y & cold[None, :])
    out["random_cold"] = recall_at_k(np.where(cold[None, :], rng.random(Y.shape), -np.inf), np.zeros_like(train),
                                     Y & cold[None, :])
    return out


# ---------------------------------------------- section 4: how many candidates
def candidates_experiment(ks=(10, 20, 50, 100, 200), seed: int = 0) -> dict:
    """Retrieval by a cheap model (implicit ALS with d = 2), ranking of the K candidates by the true affinity (a stand-in
    for an expensive ranker with more signal). Final recall@10 as a function of K, against the ranker on everything."""
    w = make_world(seed=seed)
    train, test = split(w["Y"], seed=seed)
    P, Q = implicit_als(train, d=2, seed=seed)
    cheap = np.where(train, -np.inf, P @ Q.T)
    out = {}
    for K in ks:
        cand = np.argpartition(-cheap, K, axis=1)[:, :K]
        s = np.full(train.shape, -np.inf)
        np.put_along_axis(s, cand, np.take_along_axis(w["S"], cand, axis=1), axis=1)
        out[K] = recall_at_k(s, train, test)
    out["cheap_only"] = recall_at_k(P @ Q.T, train, test)
    out["ranker_all"] = recall_at_k(w["S"], train, test)
    return out


# ---------------------------------------------- section 5: off-policy evaluation
def ope_experiment(eps_values=(0.05, 0.2, 1.0), n_logs: int = 20000, reps: int = 200, seed: int = 0) -> dict:
    """Five user segments, ten articles, known click probabilities. The logging policy shows its favourite article for the
    segment with probability 1 - eps + eps/10, any other with eps/10. The target policy is a different deterministic
    policy. Compare the true value with the IPS and SNIPS estimates over `reps` independent logs."""
    rng = np.random.default_rng(seed)
    G, A = 5, 10
    ctr = rng.uniform(0.01, 0.08, (G, A))
    seg_prob = np.array([0.4, 0.25, 0.15, 0.12, 0.08])
    logging_fav = rng.integers(0, A, G)
    target = ctr.argmax(1)                                   # the policy we want to evaluate
    true_value = float(seg_prob @ ctr[np.arange(G), target])
    logging_value = {}
    out = {"true_value": true_value, "target_matches_logging": int((target == logging_fav).sum())}
    for eps in eps_values:
        est = {"ips": [], "snips": []}
        for _ in range(reps):
            g = rng.choice(G, n_logs, p=seg_prob)
            explore = rng.random(n_logs) < eps
            a = np.where(explore, rng.integers(0, A, n_logs), logging_fav[g])
            prob = np.where(a == logging_fav[g], 1 - eps + eps / A, eps / A)
            r = rng.random(n_logs) < ctr[g, a]
            ips, snips = ips_value(a, r, prob, target[g])
            est["ips"].append(ips)
            est["snips"].append(snips)
        logging_value[eps] = float(seg_prob @ ((1 - eps) * ctr[np.arange(G), logging_fav] + eps * ctr.mean(1)))
        out[eps] = {k: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))} for k, v in est.items()}
        out[eps]["logging_value"] = logging_value[eps]
    return out


# ---------------------------------------------- section 6: feedback loop
def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def feedback_loop(eps_values=(0.0, 0.05, 0.2), rounds: int = 200, users_per_round: int = 500, n_items: int = 200,
                  k: int = 5, seed: int = 0) -> dict:
    """Each round, every arriving user is shown k items: the top-k by observed click-through clicks / (shows + 1) (an
    item never shown scores 0; ties broken at random) with probability 1 - eps per slot, a random item otherwise. Click probability is the item's true quality. Track the
    Gini coefficient of impressions, the share of the true top-10 items ever shown at least 100 times, and the mean true
    click probability of what is shown, against the oracle that always shows the true top-k."""
    out = {}
    for eps in eps_values:
        rng = np.random.default_rng(seed)
        quality = rng.beta(2, 30, n_items)
        clicks = np.zeros(n_items)
        shows = np.zeros(n_items)
        utility = []
        for _ in range(rounds):
            est = clicks / (shows + 1) + 1e-9 * rng.random(n_items)
            top = np.argsort(-est)[:k]
            for _u in range(users_per_round):
                slate = top.copy()
                swap = rng.random(k) < eps
                slate[swap] = rng.integers(0, n_items, swap.sum())
                c = rng.random(k) < quality[slate]
                np.add.at(shows, slate, 1)
                np.add.at(clicks, slate, c)
                utility.append(quality[slate].mean())
        best = np.argsort(-quality)[:10]
        out[eps] = {"gini": gini(shows), "top10_discovered": float((shows[best] >= 100).mean()),
                    "utility": float(np.mean(utility)), "utility_last": float(np.mean(utility[-users_per_round * 20:]))}
    rng = np.random.default_rng(seed)
    quality = rng.beta(2, 30, n_items)
    out["oracle_utility"] = float(np.sort(quality)[-k:].mean())
    out["mean_quality"] = float(quality.mean())
    return out
