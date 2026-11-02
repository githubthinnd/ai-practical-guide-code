"""Pretraining large language models (chapter: Pretraining Large Language Models).

Every experiment uses a synthetic language whose entropy rate is known exactly: a second-order Markov chain over
16 tokens, drawn hierarchically so that unigram, bigram and trigram statistics each carry information. The exact
entropy rate is the floor no model can beat in expectation, so losses, scaling-law fits and contamination can all
be checked against it. Small GPTs (aiguide.mini_gpt) train on one CPU thread. Requires numpy, scipy and torch.
"""
import math
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from aiguide.mini_gpt import GPT, GPTConfig


# ---------------------------------------------- listings
def next_token_loss(model, tokens):
    """Mean cross-entropy of predicting tokens[:, t+1] from
    tokens[:, :t+1]; the target is the input shifted by one."""
    logits, _ = model(tokens[:, :-1])
    V = logits.size(-1)
    targets = tokens[:, 1:].reshape(-1)
    return F.cross_entropy(logits.reshape(-1, V), targets)


def minhash_signature(tokens, k=3, num_hashes=64, seed=0):
    """MinHash of the set of k-token shingles: for each of
    num_hashes random hash functions, the smallest hash value."""
    shingles = {hash(tuple(tokens[i:i + k]))
                for i in range(len(tokens) - k + 1)}
    p = (1 << 61) - 1                      # a Mersenne prime
    rng = random.Random(seed)
    params = [(rng.randrange(1, p), rng.randrange(p))
              for _ in range(num_hashes)]
    return [min((a * (s % p) + b) % p for s in shingles)
            for a, b in params]


def training_flops(n_params, n_tokens):
    """Training compute C = 6 N D: 2 N per token forward,
    4 N per token backward."""
    return 6 * n_params * n_tokens


def compute_optimal(C, A, B, alpha, beta):
    """N, D minimizing E + A/N^alpha + B/D^beta subject to
    6 N D = C (closed form from the Lagrange condition)."""
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)


# ---------------------------------------------- helpers
@contextmanager
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def shingles(tokens, k: int = 3) -> set:
    return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def minhash_similarity(sig_a, sig_b) -> float:
    """Fraction of hash functions on which the two minima agree: an unbiased estimate of the Jaccard index."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


# ---------------------------------------------- the synthetic language
V, ORDER = 16, 2


def make_source(a1: float = 0.5, a2: float = 5.0, seed: int = 0) -> np.ndarray:
    """P[a, b, :] = p(next | previous two tokens a, b). Bigram rows are drawn around a unigram distribution and
    trigram rows around the bigram row of their last token, so every order adds some information."""
    rng = np.random.default_rng(seed)
    p0 = rng.dirichlet(np.full(V, 1.0))
    P1 = np.stack([rng.dirichlet(a1 * V * p0 + 1e-3) for _ in range(V)])
    return np.stack([[rng.dirichlet(a2 * P1[b] + 1e-3) for b in range(V)] for _ in range(V)])


def entropy_rate(P: np.ndarray) -> float:
    """Exact entropy rate (nats per token): stationary distribution of the pair chain times row entropies."""
    from scipy.special import xlogy
    S = V * V
    T = np.zeros((S, S))
    for a in range(V):
        for b in range(V):
            T[a * V + b, b * V:(b + 1) * V] = P[a, b]
    pi = np.full(S, 1 / S)
    for _ in range(5000):
        pi = pi @ T
    return float(pi @ (-xlogy(P, P).sum(-1).reshape(S)))


def lower_order_entropies(x: np.ndarray) -> tuple[float, float]:
    """Plug-in unigram entropy and bigram conditional entropy of a long sample (nats)."""
    from scipy.special import xlogy
    c1 = np.bincount(x, minlength=V) / len(x)
    c2 = np.zeros((V, V))
    np.add.at(c2, (x[:-1], x[1:]), 1)
    p2 = c2 / c2.sum()
    rows = p2.sum(1, keepdims=True)
    return float(-xlogy(c1, c1).sum()), float(-(xlogy(p2, p2) - xlogy(p2, rows)).sum())


def sample(P: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.empty(n, dtype=np.int64)
    x[:2] = rng.integers(0, V, 2)
    cdf = P.cumsum(-1)
    u = rng.random(n)
    for t in range(2, n):
        x[t] = min(int(np.searchsorted(cdf[x[t - 2], x[t - 1]], u[t])), V - 1)
    return x


def true_token_losses(P: np.ndarray, x: np.ndarray) -> np.ndarray:
    """-log p(x_t | x_{t-2}, x_{t-1}) under the true source, for t >= 2."""
    return -np.log(P[x[:-2], x[1:-1], x[2:]])


def window_true_losses(P: np.ndarray, seq: np.ndarray, T: int = 32) -> np.ndarray:
    """True-source losses on exactly the targets scored by `evaluate` (positions 2..T-1 of each window)."""
    n = (len(seq) - 1) // T * T
    out = []
    for w in range(0, n, T):
        x = seq[w:w + T + 1]                 # inputs x[0..T-1], targets x[1..T]; scored targets x[3..T]
        out.append(-np.log(P[x[1:T - 1], x[2:T], x[3:T + 1]]))
    return np.concatenate(out)


class Language:
    """The chapter's source, a 4M-token training stream and a 64000-token test stream."""

    def __init__(self):
        self.P = make_source()
        self.H = entropy_rate(self.P)
        self.train = sample(self.P, 2 ** 22 + 1, seed=1)
        self.test = sample(self.P, 32 * 2000 + 1, seed=99)


# ---------------------------------------------- training a small GPT
def evaluate(model, seq: np.ndarray, T: int = 32) -> float:
    """Test loss in nats per token, skipping the first two positions of each window (no full context)."""
    tt = torch.from_numpy(seq[: (len(seq) - 1) // T * T + 1])
    x, y = tt[:-1].view(-1, T), tt[1:].view(-1, T)
    with torch.no_grad():
        logits, _ = model(x)
    return F.cross_entropy(logits[:, 2:].reshape(-1, V), y[:, 2:].reshape(-1)).item()


def train_gpt(data: np.ndarray, d_model: int, n_layer: int = 2, T: int = 32, B: int = 8, lr: float = 3e-3,
              seed: int = 0):
    """AdamW, linear warm-up over 20 steps then linear decay; len(data) // (T B) steps of random windows,
    so each token is seen about once. Returns the model and its number of parameters."""
    with one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = GPT(GPTConfig(V, T, n_layer, max(1, d_model // 16), d_model))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        steps = (len(data) - 1) // (T * B)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (1 - s / steps))
        d = torch.from_numpy(data)
        for _ in range(steps):
            idx = torch.randint(0, len(data) - T - 1, (B,), generator=g)
            batch = torch.stack([d[i:i + T + 1] for i in idx])
            loss = next_token_loss(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
    return model, sum(p.numel() for p in model.parameters())


GRID_D = (8, 16, 32, 64)
GRID_TOKENS = (2 ** 15, 2 ** 17, 2 ** 19, 2 ** 21)


def scaling_grid(lang: Language | None = None, seeds=(0, 1)) -> dict:
    """Test loss (mean over seeds) for every model width and token budget."""
    lang = lang or Language()
    out = {}
    with one_thread():
        for dm in GRID_D:
            for tok in GRID_TOKENS:
                losses, n = [], None
                for s in seeds:
                    model, n = train_gpt(lang.train[:tok + 1], dm, seed=s)
                    losses.append(evaluate(model, lang.test))
                out[(dm, tok)] = (n, float(np.mean(losses)))
    return out


def fit_scaling_law(grid: dict, H: float | None = None) -> dict:
    """Least-squares fit of L = E + A/N^alpha + B/D^beta; with H given, E is fixed to H."""
    from scipy.optimize import curve_fit
    N = np.array([v[0] for v in grid.values()], float)
    D = np.array([k[1] for k in grid], float)
    L = np.array([v[1] for v in grid.values()])
    if H is None:
        f = lambda X, E, A, a, B, b: E + A / X[0] ** a + B / X[1] ** b
        p, _ = curve_fit(f, (N, D), L, p0=(1.3, 10, 0.5, 100, 0.5), maxfev=20000)
        E, A, a, B, b = p
    else:
        f = lambda X, A, a, B, b: H + A / X[0] ** a + B / X[1] ** b
        p, _ = curve_fit(f, (N, D), L, p0=(10, 0.5, 100, 0.5), maxfev=20000)
        E, (A, a, B, b) = H, p
    pred = E + A / N ** a + B / D ** b
    return {"E": float(E), "A": float(A), "alpha": float(a), "B": float(B), "beta": float(b),
            "rmse": float(np.sqrt(np.mean((pred - L) ** 2)))}


# ---------------------------------------------- data quality: duplication and contamination
def contamination(lang: Language | None = None, d_model: int = 64, budget: int = 2 ** 19, block: int = 512,
                  repeats: int = 256) -> dict:
    """Same token budget, two training sets: clean, and one in which a 512-token block of the *test* stream is
    repeated 256 times (25% of the budget). Losses on the leaked block and on the rest of the test stream, with the
    true source's loss on the leaked block and its standard error."""
    lang = lang or Language()
    leak = lang.test[:block]
    rest = lang.test[block:]
    clean_data = lang.train[:budget + 1]
    dirty = np.concatenate([lang.train[:budget - repeats * block]] + [leak] * repeats)
    out = {}
    for name, data in (("clean", clean_data), ("contaminated", dirty)):
        model, _ = train_gpt(data, d_model)
        out[name] = (evaluate(model, leak), evaluate(model, rest))
    tl = window_true_losses(lang.P, leak)
    out["true_leak"] = float(tl.mean())
    out["true_leak_se"] = float(tl.std(ddof=1) / math.sqrt(len(tl)))
    out["unique_fraction"] = (budget - repeats * block + block) / budget
    return out


# ---------------------------------------------- in-context learning: copy a sequence seen earlier in the context
ICL_K, ICL_LEN = 8, 24


def copy_batch(n: int, gen: torch.Generator):
    """Each sequence: a random permutation a of tokens 0..7, filler tokens 8..15 of random length r in 0..8, then a
    again, then filler up to length 24. Returns the sequences and the positions of the second copy of a."""
    a = torch.stack([torch.randperm(ICL_K, generator=gen) for _ in range(n)])
    r = torch.randint(0, ICL_K + 1, (n,), generator=gen)
    x = torch.randint(ICL_K, V, (n, ICL_LEN), generator=gen)
    x[:, :ICL_K] = a
    pos = ICL_K + r[:, None] + torch.arange(ICL_K)[None, :]
    x.scatter_(1, pos, a)
    return x, pos


def no_context_reference() -> float:
    """Mean loss on tokens 2..8 of the second copy for a predictor that knows the format but ignores the first copy:
    the next token is uniform over the permutation tokens not yet seen in the second copy."""
    return sum(math.log(ICL_K - i) for i in range(1, ICL_K)) / (ICL_K - 1)


def icl_curve(n_layer: int = 2, d_model: int = 64, steps: int = 3000, every: int = 250, B: int = 32,
              lr: float = 1e-3, seed: int = 0) -> list[tuple[int, float]]:
    """Every `every` steps, the test loss on tokens 2..8 of the second copy. The first copy is in the context and
    the offset of the second copy varies, so the Bayes loss is 0."""
    with one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = GPT(GPTConfig(V, ICL_LEN, n_layer, max(1, d_model // 16), d_model))
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        xt, pt = copy_batch(2000, torch.Generator().manual_seed(123))
        targets = pt[:, 1:]
        log = []
        for s in range(steps + 1):
            if s % every == 0:
                model.eval()
                with torch.no_grad():
                    logits, _ = model(xt[:, :-1])
                lp = -F.log_softmax(logits, -1)                  # lp[:, t] predicts x[:, t+1]
                rows = torch.arange(len(xt))[:, None]
                log.append((s, lp[rows, targets - 1, xt.gather(1, targets)].mean().item()))
                model.train()
            if s == steps:
                break
            loss = next_token_loss(model, copy_batch(B, g)[0])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return log
