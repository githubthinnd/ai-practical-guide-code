"""Worked answers to the [C] exercises of the Deep Learning part (Appendix E).

Each function reproduces the numbers printed in book/appendices/solutions/deep-learning/{vi,en}.tex and, where the
exercise asks for it, calls the chapter's own function. Requires numpy and torch (extras `ml`, `dl`).
"""
import math

import numpy as np

from aiguide import cnn, embeddings, neural_nets, sequences

# ---------------------------------------------------------------- neural networks
OR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]


def perceptron_or():
    """Exercise neural-networks:c1: the perceptron rule on OR, eta = 1, w = 0, b = 0."""
    return neural_nets.perceptron_train(OR)


def backprop_y0():
    """Exercise neural-networks:c2: the chapter's forward and backward pass with label y = 0."""
    x, W1, b1, w2, b2 = [1, 2], [[0.1, 0.2], [-0.3, 0.4]], [0, 0.1], [0.7, -0.5], 0.2
    return neural_nets.two_layer_pass(x, W1, b1, w2, b2, 0), neural_nets.two_layer_pass(x, W1, b1, w2, b2, 1)


# ---------------------------------------------------------------- PyTorch
def parameter_memory(n: float = 7e9) -> dict:
    """Exercise pytorch:c1: bytes for n parameters, in GB (10^9) and GiB (2^30)."""
    return {name: (n * size / 1e9, n * size / 2 ** 30) for name, size in (("float32", 4), ("bfloat16", 2), ("float16", 2))}


def bfloat16_round(x: float) -> float:
    """Exercise pytorch:c1: the value x after rounding to bfloat16 (round to nearest, ties to even)."""
    import torch
    return float(torch.tensor(x, dtype=torch.float64).to(torch.bfloat16))


def bfloat16_sum(a: float, b: float) -> float:
    """a + b computed in bfloat16 (both operands are exactly representable)."""
    import torch
    return float(torch.tensor(a, dtype=torch.bfloat16) + torch.tensor(b, dtype=torch.bfloat16))


# ---------------------------------------------------------------- training deep networks
def init_stds(n_in: int = 512, n_out: int = 256) -> dict:
    """Exercise training-deep-nets:c1: Xavier and He standard deviations, and the ReLU propagation factor of the
    nn.Linear default (sigma^2 = 1/(3n)), which is n sigma^2 / 2 = 1/6 whatever the width."""
    n = n_in
    return {"xavier": math.sqrt(2 / (n_in + n_out)), "he": math.sqrt(2 / n_in),
            "default_std": math.sqrt(1 / (3 * n)), "default_factor": n * (1 / (3 * n)) / 2}


# ---------------------------------------------------------------- CNN
IMAGE = np.array([[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 0], [1, 0, 1, 2]])
KERNEL = np.array([[1, 0], [0, -1]])


def conv_outputs():
    """Exercise cnn-vision:c1: stride 1 and stride 2, no padding, with the chapter's conv2d."""
    return cnn.conv2d(IMAGE, KERNEL, 1), cnn.conv2d(IMAGE, KERNEL, 2)


def conv_layer_and_rf() -> dict:
    """Exercise cnn-vision:c2: output side, parameter count, and the receptive field of conv-conv-pool-conv-conv."""
    return {"side": cnn.out_size(64, 5, 2, 2), "params": 16 * (3 * 5 * 5 + 1),
            "rf": cnn.receptive_field([(3, 1), (3, 1), (2, 2), (3, 1), (3, 1)])}


BOXES = [(10, 10, 50, 50), (12, 12, 52, 52), (60, 60, 90, 90), (30, 30, 70, 70)]
SCORES = [0.9, 0.8, 0.7, 0.6]


def nms_and_dice(threshold: float = 0.1, mask_iou: float = 0.5) -> dict:
    """Exercise cnn-vision:c3: NMS of the chapter's four boxes at a low threshold; Dice from IoU."""
    return {"keep": cnn.nms(BOXES, SCORES, threshold), "iou12": cnn.iou(BOXES[0], BOXES[1]),
            "iou14": cnn.iou(BOXES[0], BOXES[3]), "iou34": cnn.iou(BOXES[2], BOXES[3]),
            "dice": 2 * mask_iou / (1 + mask_iou)}


# ---------------------------------------------------------------- sequence models
def ar1(phi: float = -0.5, sigma: float = 2.0, x_prev: float = 3.0) -> dict:
    """Exercise sequence-models:c1."""
    var = sigma ** 2 / (1 - phi ** 2)
    return {"var": var, "forecast": phi * x_prev, "mse": sigma ** 2, "r2": 1 - sigma ** 2 / var}


def rnn_w15() -> dict:
    """Exercise sequence-models:c2: the scalar RNN with w = 1.5, its BPTT factors, and the stable fixed point of
    h = tanh(1.5 h) reached with zero input, where the factor is below 1."""
    hs, factors = sequences.scalar_rnn([1, 0, -1], 1.5, 1.0)
    h = 1.0
    for _ in range(200):
        h = math.tanh(1.5 * h)
    return {"h": hs, "factors": factors, "product": factors[1] * factors[2],
            "pre": [1.5 * hs[0], 1.5 * hs[1] - 1], "threshold": math.sqrt(1 - 1 / 1.5),
            "fixed": h, "fixed_factor": 1.5 * (1 - h ** 2)}


def attention_s_minus1() -> dict:
    """Exercise sequence-models:c3 with the chapter's additive_attention (in float64)."""
    import torch
    t = lambda v: torch.tensor(v, dtype=torch.float64)
    H = [-0.5, 0.5, 1.0]
    alpha, ctx = sequences.additive_attention(t([-1.0]), t([[h] for h in H]), t([[1.0]]), t([[2.0]]), t([1.5]))
    e = [1.5 * math.tanh(-1 + 2 * h) for h in H]
    exps = [math.exp(v) for v in e]
    return {"pre": [-1 + 2 * h for h in H], "e": e, "exp": exps, "sum": sum(exps),
            "alpha": alpha.tolist(), "ctx": float(ctx[0])}


# ---------------------------------------------------------------- representation learning
COUNTS = np.array([[8, 1, 6], [1, 7, 6], [3, 3, 5]], dtype=float)   # rows wifi, cước, tôi; columns sóng, phí, bị


def pmi_cosine() -> dict:
    """Exercise representation-learning:c1 with the chapter's ppmi and cosine."""
    P = embeddings.ppmi(COUNTS)
    return {"pmi_cuoc_phi": embeddings.pmi(7, 14, 11, 40), "ratio_cuoc_phi": 7 * 40 / (14 * 11),
            "pmi_toi_song": embeddings.pmi(3, 11, 12, 40), "ratio_toi_song": 3 * 40 / (11 * 12),
            "ppmi": P, "cos": embeddings.cosine(P[1], P[2]),
            "dot": float(P[1] @ P[2]), "norm_cuoc": float(np.linalg.norm(P[1])), "norm_toi": float(np.linalg.norm(P[2]))}


def infonce_half() -> dict:
    """Exercise representation-learning:c2: tau = 0.5 with the chapter's info_nce_single; gradients (p - 1[i=0])/tau."""
    cos = [0.8, 0.5, 0.1, -0.3]
    loss, p = embeddings.info_nce_single(cos, 0.5)
    s = [c / 0.5 for c in cos]
    grad = [(pi - (i == 0)) / 0.5 for i, pi in enumerate(p)]
    return {"scores": s, "sumexp": sum(math.exp(v) for v in s), "loss": loss, "p": p.tolist(), "grad": grad}


def als_lambda1() -> dict:
    """Exercise representation-learning:c3: lambda = 1 with the chapter's als_user."""
    Q, r = np.array([[1, 0.5], [0.2, 1]]), np.array([2.0, -1.0])
    A = Q.T @ Q + np.eye(2)
    p = embeddings.als_user(Q, r, 1.0)
    return {"A": A, "b": Q.T @ r, "det": float(np.linalg.det(A)), "adj_b": [A[1, 1] * 1.8, -A[0, 1] * 1.8],
            "p": p, "pred": Q @ p, "pred_q3": float(np.array([0.6, 0.6]) @ p)}


# ---------------------------------------------------------------- generative models
def kl_terms() -> dict:
    """Exercise generative-models:c1: closed-form KL(N(mu, sigma^2) || N(0, 1))."""
    cases = [(0, 1), (1, 1), (0, 0.5), (2, 0.1)]
    return {c: 0.5 * (c[0] ** 2 + c[1] ** 2 - 1 - math.log(c[1] ** 2)) for c in cases}


def forward_constant_beta(beta: float = 0.01) -> dict:
    """Exercise generative-models:c2: alpha_bar_t = (1 - beta)^t and the first t with alpha_bar_t < 0.01."""
    t_star = math.ceil(math.log(0.01) / math.log(1 - beta))
    return {"ab": {t: (1 - beta) ** t for t in (10, 100, 500)}, "bound": math.log(0.01) / math.log(1 - beta),
            "t_star": t_star, "ab_before": (1 - beta) ** (t_star - 1), "ab_star": (1 - beta) ** t_star}


def optimal_discriminator(x: float) -> float:
    """Exercise generative-models:c3: D*(x) for p_data = N(0, 1), p_g = N(2, 1), computed from the densities."""
    pd, pg = math.exp(-x ** 2 / 2), math.exp(-(x - 2) ** 2 / 2)
    return pd / (pd + pg)


def als_norms() -> dict:
    """Exercise representation-learning:c3: length of p_u for lambda = 0.1 and lambda = 1."""
    Q, r = np.array([[1, 0.5], [0.2, 1]]), np.array([2.0, -1.0])
    return {lam: float(np.linalg.norm(embeddings.als_user(Q, r, lam))) for lam in (0.1, 1.0)}


def infonce_hard_share(tau: float) -> float:
    """Share of the total push on the negatives that goes to the hard negative (cosine 0.5): p_1 / (1 - p_0)."""
    _, p = embeddings.info_nce_single([0.8, 0.5, 0.1, -0.3], tau)
    return float(p[1] / (1 - p[0]))


# ================================================================ [N] exercises (proofs checked numerically)
def perceptron_mistakes(X, y01, epochs: int = 1000) -> int:
    """neural-networks:n1: perceptron without intercept (w = 0, eta = 1) cycled until no mistake; returns #updates."""
    w = np.zeros(X.shape[1])
    ys = 2 * np.asarray(y01) - 1
    updates = 0
    for _ in range(epochs):
        clean = True
        for x, yp in zip(X, ys):
            if yp * (w @ x) <= 0:                # a mistake under y_hat = 1[w.x > 0]
                w = w + yp * x
                updates += 1
                clean = False
        if clean:
            return updates
    raise RuntimeError("did not converge")


def separable_data(n: int = 200, d: int = 5, margin: float = 0.1, seed: int = 0):
    """Random linearly separable data through the origin; returns X, labels, R and gamma for the generating w*."""
    rng = np.random.default_rng(seed)
    w_star = rng.standard_normal(d)
    w_star /= np.linalg.norm(w_star)
    X = rng.standard_normal((4 * n, d))
    X = X[np.abs(X @ w_star) >= margin][:n]
    y = (X @ w_star > 0).astype(int)
    return X, y, float(np.linalg.norm(X, axis=1).max()), float(np.min((2 * y - 1) * (X @ w_star)))


def relu_net_pieces(a, w, b, c=0.0, lo: float = -50.0, hi: float = 50.0) -> int:
    """neural-networks:n2: number of maximal affine pieces of x -> c + sum a_i ReLU(w_i x + b_i) on [lo, hi]."""
    a, w, b = map(np.asarray, (a, w, b))
    kinks = sorted({float(-bi / wi) for wi, bi in zip(w, b) if wi != 0 and lo < -bi / wi < hi})
    edges = [lo] + kinks + [hi]
    slopes = []
    for left, right in zip(edges[:-1], edges[1:]):
        x = 0.5 * (left + right)
        slopes.append(float(np.sum(a * w * (w * x + b > 0))))
    pieces = 1 + sum(1 for s0, s1 in zip(slopes[:-1], slopes[1:]) if abs(s1 - s0) > 1e-12)
    return pieces


def momentum_no_decay(eta: float = 0.1, steps: int = 100) -> dict:
    """pytorch:n1: w_{t+1} = w_t - eta sum_{k<=t} w_k from w_0 = 1, the recurrence w_{t+1} = (2 - eta) w_t - w_{t-1},
    the conserved quadratic form and the oscillation period 2 pi / theta with cos theta = 1 - eta / 2."""
    w, acc = [1.0], 0.0
    for _ in range(steps):
        acc += w[-1]
        w.append(w[-1] - eta * acc)
    rec = [1.0, 1 - eta]
    for _ in range(steps - 1):
        rec.append((2 - eta) * rec[-1] - rec[-2])
    c = 2 - eta
    q = [w[t] ** 2 + w[t - 1] ** 2 - c * w[t] * w[t - 1] for t in range(1, steps + 1)]
    theta = math.acos(1 - eta / 2)
    B = (1 - eta - math.cos(theta)) / math.sin(theta)
    return {"w": w, "rec": rec, "Q": q, "theta": theta, "period": 2 * math.pi / theta, "amp": math.hypot(1.0, B),
            "closed": [math.cos(t * theta) + B * math.sin(t * theta) for t in range(steps + 1)]}


def dropout_moments(p: float = 0.5, n: int = 10000, seed: int = 0) -> dict:
    """pytorch:n2: mean and variance of nn.Dropout(p) applied to n ones (seed fixed), against 1 and p / (1 - p)."""
    import torch
    torch.manual_seed(seed)
    out = torch.nn.Dropout(p=p).train()(torch.ones(n)).double()
    return {"mean": float(out.mean()), "var": float(out.var(unbiased=False)), "theory_var": p / (1 - p),
            "se": math.sqrt(p / (1 - p) / n)}


def gd_quadratic(eta: float, start=(1.0, 1.0), mu: float = 1.0, L: float = 100.0, tol: float = 1e-6,
                 max_steps: int = 100000) -> int:
    """training-deep-nets:n1: steps of gradient descent on f = (mu x^2 + L y^2) / 2 until f < tol (-1 if diverged)."""
    x, y = start
    for t in range(1, max_steps + 1):
        x, y = (1 - eta * mu) * x, (1 - eta * L) * y
        f = 0.5 * (mu * x * x + L * y * y)
        if f < tol:
            return t
        if f > 1e12:
            return -1
    return -1


def relu_second_moment_ratio(kind: str, n: int = 400000, seed: int = 0) -> float:
    """training-deep-nets:n2: E[max(0, z)^2] / E[z^2] for a symmetric z (normal, laplace, uniform, rademacher) or for
    a trained-like layer where the weights are aligned with the input ('aligned', z = |w| . |a| >= 0)."""
    rng = np.random.default_rng(seed)
    if kind == "normal":
        z = rng.standard_normal(n)
    elif kind == "laplace":
        z = rng.laplace(size=n)
    elif kind == "uniform":
        z = rng.uniform(-1, 1, n)
    elif kind == "rademacher":
        z = rng.choice([-1.0, 1.0], n)
    elif kind == "aligned":
        a = np.maximum(rng.standard_normal((n // 100, 64)), 0)
        w = np.sign(a) * np.abs(rng.standard_normal(a.shape)) * 0.1
        z = (w * a).sum(axis=1)
    else:
        raise ValueError(kind)
    return float(np.mean(np.maximum(z, 0) ** 2) / np.mean(z ** 2))


def circular_conv(x, k):
    """cnn-vision:n1: stride-1 cross-correlation of eq. (conv) with circular padding, one channel."""
    out = np.zeros_like(x, dtype=float)
    for u in range(k.shape[0]):
        for v in range(k.shape[1]):
            out += k[u, v] * np.roll(x, (-u, -v), axis=(0, 1))
    return out


def max_pool2(x):
    H, W = x.shape
    return x.reshape(H // 2, 2, W // 2, 2).max(axis=(1, 3))


def pooling_counterexample() -> dict:
    x = np.array([[1, 2, 0, 0], [1, 2, 0, 0]], dtype=float)
    shifted = np.roll(x, 1, axis=1)
    p, ps = max_pool2(x), max_pool2(shifted)
    any_shift = any(np.array_equal(ps, np.roll(p, s, axis=1)) for s in range(p.shape[1]))
    return {"pool": p[0].tolist(), "pool_shifted": ps[0].tolist(), "is_translate": any_shift}


def receptive_span(layers) -> int:
    """cnn-vision:n2: width of the input interval reaching unit 0 of the last layer, by propagating index sets."""
    idx = {0}
    for k, s in reversed(layers):
        idx = {p * s + u for p in idx for u in range(k)}
    return max(idx) - min(idx) + 1


def ar1_autocorr(phi: float = 0.8, sigma: float = 1.0, n: int = 400000, lags=(1, 2, 5), seed: int = 0) -> dict:
    """sequence-models:n1: simulated stationary AR(1): variance and lag-k autocorrelation."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sigma, n)
    x = np.empty(n)
    x[0] = rng.normal(0, sigma / math.sqrt(1 - phi ** 2))    # start in the stationary law
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return {"var": float(x.var()), "corr": {k: float(np.corrcoef(x[k:], x[:-k])[0, 1]) for k in lags}}


def bptt_counterexamples() -> dict:
    """sequence-models:n2: (i) nilpotent W with sigma_max = 5, Jacobian product exactly 0 after two steps;
    (ii) scalar w = 2 with constant input 3: the unit saturates and the per-step factor is tiny."""
    W = np.array([[0.0, 5.0], [0.0, 0.0]])
    rng = np.random.default_rng(0)
    D1, D2 = np.diag(rng.uniform(0, 1, 2)), np.diag(rng.uniform(0, 1, 2))
    prod = D2 @ W @ D1 @ W
    h, factors = 0.0, []
    for _ in range(10):
        h = math.tanh(2 * h + 3)
        factors.append(2 * (1 - h * h))
    return {"sigma_max": float(np.linalg.svd(W, compute_uv=False)[0]), "prod_norm": float(np.linalg.norm(prod, 2)),
            "factor": factors[-1], "factor10": float(np.prod(factors[1:])), "h": h}


def bptt_bound_check(trials: int = 200, h: int = 6, T: int = 8, seed: int = 0) -> float:
    """sequence-models:n2: max over random RNN runs of ||dh_T/dh_t||_2 / sigma_max(W)^(T - t) (must be <= 1)."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        W = rng.normal(0, rng.uniform(0.1, 1.0), (h, h))
        hs = [np.zeros(h)]
        for _ in range(T):
            hs.append(np.tanh(W @ hs[-1] + rng.normal(0, 1, h)))
        smax = np.linalg.svd(W, compute_uv=False)[0]
        J = np.eye(h)
        for k in range(T, 0, -1):
            J = J @ np.diag(1 - hs[k] ** 2) @ W
            worst = max(worst, np.linalg.norm(J, 2) / smax ** (T - k + 1))
    return float(worst)


def sgns_optimum(a: float, b: float) -> float:
    """representation-learning:n1: argmin of g(x) = -a ln s(x) - b ln s(-x) is ln(a / b)."""
    return math.log(a / b)


def sgns_lowrank_target(seed: int = 0) -> dict:
    """representation-learning:n1: a positive count table, target M = PMI - ln k, its rank, and W C^T = M at d = rank."""
    rng = np.random.default_rng(seed)
    C = rng.integers(1, 20, (6, 5)).astype(float)
    total = C.sum()
    M = np.log(C * total / np.outer(C.sum(1), C.sum(0))) - math.log(5)
    U, s, Vt = np.linalg.svd(M)
    r = int(np.sum(s > 1e-10))
    W, Cv = U[:, :r] * np.sqrt(s[:r]), Vt[:r].T * np.sqrt(s[:r])
    return {"rank": r, "err": float(np.abs(W @ Cv.T - M).max())}


def linear_ae(seed: int = 0, n: int = 500, D: int = 5, d: int = 2, singular: bool = False) -> dict:
    """representation-learning:n2: optimal loss of a linear autoencoder equals the sum of dropped eigenvalues; every
    (A U_d^T, U_d A^-1) attains it; with a zero-variance direction, an encoder leaking into it also attains it."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D)) @ np.diag([3.0, 2.0, 1.5, 1.0, 0.5])
    if singular:
        X[:, -1] = 0.0
    X -= X.mean(0)
    S = X.T @ X / n
    lam, U = np.linalg.eigh(S)
    lam, U = lam[::-1], U[:, ::-1]
    Ud = U[:, :d]

    def loss(E, G):
        return float(np.mean(np.sum((X - X @ E.T @ G.T) ** 2, axis=1)))

    A = rng.standard_normal((d, d))
    out = {"dropped": float(lam[d:].sum()), "pca": loss(Ud.T, Ud), "A": loss(A @ Ud.T, Ud @ np.linalg.inv(A))}
    E2, G2 = Ud.T + 0.05 * rng.standard_normal((d, D)), Ud
    out["perturbed"] = loss(E2, G2)
    if singular:
        e_null = np.zeros(D)
        e_null[-1] = 1.0
        E3 = Ud.T + np.outer(np.ones(d), e_null)          # leaks into the null direction of X
        out["leak"] = loss(E3, Ud)
        out["leak_is_form"] = bool(np.allclose(E3, (E3 @ Ud) @ Ud.T))
    return out


def infonce_batch_bound(I: float = 6.0, tol: float = 0.5) -> dict:
    """representation-learning:n3: ln N - L_N <= ln N, so error <= tol needs ln N >= I - tol."""
    nmin = math.exp(I - tol)
    return {"nmin_real": nmin, "nmin": math.ceil(nmin)}


def gan_value_at_optimum(mu_g: float = 1.0) -> dict:
    """generative-models:n1: V(D*, G) by quadrature for p_data = N(0, 1), p_g = N(mu_g, 1), and -ln 4 + 2 JS."""
    x = np.linspace(-12, 12 + mu_g, 400001)
    dx = x[1] - x[0]
    pd = np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
    pg = np.exp(-(x - mu_g) ** 2 / 2) / math.sqrt(2 * math.pi)
    D = pd / (pd + pg)
    V = float(np.sum(pd * np.log(D) + pg * np.log(1 - D)) * dx)
    m = (pd + pg) / 2
    js = float(0.5 * np.sum(pd * np.log(pd / m) + pg * np.log(pg / m)) * dx)
    other = float(np.sum(pd * np.log(0.9 * D + 0.05) + pg * np.log(1 - 0.9 * D - 0.05)) * dx)
    return {"V": V, "js": js, "formula": -math.log(4) + 2 * js, "V_other": other}


def forward_closed_form_check(s: float = 2.0, n: int = 200000, seed: int = 0) -> dict:
    """generative-models:n2: run the chain x_t = sqrt(alpha_t) x_{t-1} + sqrt(beta_t) eps_t (linear schedule) and the
    optimal noise predictor E[eps | x_t] = sqrt(1 - ab) x_t / (ab s^2 + 1 - ab) for x_0 ~ N(0, s^2)."""
    rng = np.random.default_rng(seed)
    betas = np.linspace(1e-4, 0.02, 1000)
    x0 = rng.normal(0, s, n)
    x = x0.copy()
    for t in range(300):
        x = math.sqrt(1 - betas[t]) * x + math.sqrt(betas[t]) * rng.standard_normal(n)
    ab = float(np.prod(1 - betas[:300]))
    resid = x - math.sqrt(ab) * x0                     # should be sqrt(1 - ab) * N(0, 1), independent of x0
    eps = rng.standard_normal(n)
    xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    coef = math.sqrt(1 - ab) / (ab * s * s + 1 - ab)
    ls = float(np.sum(eps * xt) / np.sum(xt * xt))      # least-squares slope of eps on x_t
    mse_opt = float(np.mean((eps - coef * xt) ** 2))
    return {"ab": ab, "resid_var": float(resid.var()), "resid_corr": float(np.corrcoef(resid, x0)[0, 1]),
            "coef": coef, "ls": ls, "mse": mse_opt, "mse_theory": ab * s * s / (ab * s * s + 1 - ab)}
