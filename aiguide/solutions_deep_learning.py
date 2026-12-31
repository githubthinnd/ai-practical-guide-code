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


# ================================================================ [A] exercises (experiments behind the reference answers)
# ---------------------------------------------------------------- neural networks
class MLPNoMask(neural_nets.MLP):
    """neural-networks:a1: the chapter's MLP with the ReLU factor (Z1 > 0) dropped from the backward pass."""

    def backward(self, y):
        n = len(y)
        d2 = (self.p - y) / n
        self.g_w2 = self.H.T @ d2
        self.g_b2 = d2.sum()
        D1 = d2[:, None] * self.w2[None, :]                 # bug: no (self.Z1 > 0)
        self.g_W1 = self.X.T @ D1
        self.g_b1 = D1.sum(axis=0)


class MLPSquaredError(neural_nets.MLP):
    """neural-networks:a3: the chapter's MLP trained on the squared error (p - y)^2 instead of cross-entropy."""

    def loss(self, y) -> float:
        return float(np.mean((self.p - y) ** 2))

    def backward(self, y):
        n = len(y)
        d2 = 2 * (self.p - y) * self.p * (1 - self.p) / n   # chain rule through the sigmoid
        self.g_w2 = self.H.T @ d2
        self.g_b2 = d2.sum()
        D1 = d2[:, None] * self.w2[None, :] * (self.Z1 > 0)
        self.g_W1 = self.X.T @ D1
        self.g_b1 = D1.sum(axis=0)


def _run_mlp(net, X, y, lr: float, steps: int, target: float = 0.95, log=(0, 500, 1000, 1500, 2000)):
    """Full-batch gradient descent; returns the losses at the logged steps and the first step whose training
    accuracy reaches `target` (None if never)."""
    history, first = {}, None
    for t in range(steps + 1):
        net.forward(X)
        if first is None and neural_nets.accuracy(net.p, y) >= target:
            first = t
        if t in log:
            history[t] = net.loss(y)
        if t < steps:
            net.backward(y)
            net.step(lr)
    return history, first


def nn_backward_bug(lr: float = 0.5, steps: int = 2000) -> dict:
    """neural-networks:a1: gradient check and training of the correct and the buggy backward pass (circles, 2-16-1)."""
    X, y = neural_nets.circles()
    Xt, yt = neural_nets.circles(1000, 1)
    out = {}
    for name, cls in (("ok", neural_nets.MLP), ("bug", MLPNoMask)):
        gc = neural_nets.gradient_check(cls(2, 16, 0), X, y)
        net = cls(2, 16, 0)
        history, _ = _run_mlp(net, X, y, lr, steps)
        net.forward(X)
        out[name] = {"gradcheck": gc, "loss": history,
                     "train_acc": neural_nets.accuracy(net.p, y), "test_acc": neural_nets.accuracy(net.forward(Xt), yt)}
    net = MLPNoMask(2, 16, 0)                               # where the buggy loss bottoms out
    losses = []
    for _ in range(steps + 1):
        net.forward(X)
        losses.append(net.loss(y))
        net.backward(y)
        net.step(lr)
    losses = np.array(losses)
    rise = int(np.argmax(np.diff(losses) > 0))             # last step of the initial monotone decrease
    out["bug"]["first_rise"] = rise
    out["bug"]["loss_at_rise"] = float(losses[rise])
    out["bug"]["last10"] = (float(losses[-10:].min()), float(losses[-10:].max()))
    return out


def nn_width_sweep(widths=(2, 3, 4, 8, 16), seeds=range(5)) -> dict:
    """neural-networks:a2: test accuracy (1000 new points, seed 1) of 2-w-1 networks trained as in the chapter."""
    X, y = neural_nets.circles()
    Xt, yt = neural_nets.circles(1000, 1)
    return {w: [neural_nets.accuracy(neural_nets.train_mlp(X, y, d_hidden=w, seed=s)[0].forward(Xt), yt) for s in seeds]
            for w in widths}


def nn_loss_swap(lr: float = 0.5, steps: int = 2000, b2: float | None = None, seed: int = 0) -> dict:
    """neural-networks:a3: cross-entropy versus squared error, same initial weights; optionally the output bias set to
    b2 (b2 = -5 makes every initial prediction a confident p = sigmoid(-5) for class 0)."""
    X, y = neural_nets.circles()
    Xt, yt = neural_nets.circles(1000, 1)
    out = {}
    for name, cls in (("ce", neural_nets.MLP), ("mse", MLPSquaredError)):
        net = cls(2, 16, seed)
        if b2 is not None:
            net.b2 = b2
        net.forward(X)
        net.backward(y)
        g0 = float(np.sqrt((net.g_W1 ** 2).sum() + (net.g_w2 ** 2).sum()))
        net = cls(2, 16, seed)
        if b2 is not None:
            net.b2 = b2
        history, first = _run_mlp(net, X, y, lr, steps)
        net.forward(X)
        out[name] = {"loss": history, "first_095": first, "grad0": g0, "train_acc": neural_nets.accuracy(net.p, y),
                     "test_acc": neural_nets.accuracy(net.forward(Xt), yt)}
    return out


# ---------------------------------------------------------------- PyTorch
def _torch_parts():
    import torch
    from aiguide import torch_basics as tb
    return torch, tb


def _tanh_two_layer_cls():
    torch, tb = _torch_parts()

    class TanhTwoLayer(tb.TwoLayer):
        def forward(self, x):
            return self.out(torch.tanh(self.hidden(x))).squeeze(-1)
    return TanhTwoLayer


def _per_step_losses(model, X, y, lr: float, steps: int) -> list:
    """The chapter's loop (SGD, BCEWithLogitsLoss), recording the loss before every update."""
    torch, _ = _torch_parts()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    out = []
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        out.append(loss.item())
        loss.backward()
        opt.step()
    return out


def pytorch_split(lr: float = 0.5, steps: int = 2000) -> dict:
    """pytorch:a2: NumPy MLP (ReLU) against the PyTorch TwoLayer with relu, and with tanh, from the same weights."""
    torch, tb = _torch_parts()
    X, y = neural_nets.circles()
    net = neural_nets.MLP(2, 16, seed=0)
    np_losses = []
    for _ in range(steps):
        net.forward(X)
        np_losses.append(net.loss(y))
        net.backward(y)
        net.step(lr)
    ref = tb.from_numpy_mlp(neural_nets.MLP(2, 16, seed=0))
    tanh = _tanh_two_layer_cls()(2, 16).double()
    tanh.load_state_dict(ref.state_dict())
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    relu_losses = _per_step_losses(ref, Xt, yt, lr, steps)
    tanh_losses = _per_step_losses(tanh, Xt, yt, lr, steps)
    diff = [abs(a - b) for a, b in zip(tanh_losses, np_losses)]
    return {"relu_maxdiff": max(abs(a - b) for a, b in zip(relu_losses, np_losses)),
            "first_step": next(i for i, d in enumerate(diff) if d > 1e-6), "diff0": diff[0],
            "tanh0": tanh_losses[0], "numpy0": np_losses[0], "tanh_last": tanh_losses[-1], "numpy_last": np_losses[-1]}


def pytorch_bugs(lr: float = 0.5, steps: int = 2000) -> dict:
    """pytorch:a1: measurable consequences of four of the five bugs on the circles data."""
    import io
    import math as m
    torch, tb = _torch_parts()
    X, y = neural_nets.circles()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    out = {"zero_grad": tb.zero_grad_bug()}

    class SigmoidThenLogits(tb.TwoLayer):           # bug 2: probabilities fed to BCEWithLogitsLoss
        def forward(self, x):
            return torch.sigmoid(super().forward(x))

    for name, cls in (("ok", tb.TwoLayer), ("double_sigmoid", SigmoidThenLogits)):
        model = cls(2, 16).double()
        model.load_state_dict(tb.from_numpy_mlp(neural_nets.MLP(2, 16, 0)).state_dict())
        hist = tb.train(model, Xt, yt, lr, steps)
        with torch.no_grad():
            o = model(Xt)
        out[name] = {"loss": hist[-1][1], "acc_logit_rule": ((o > 0).double() == yt).double().mean().item(),
                     "acc_prob_rule": ((o > 0.5).double() == yt).double().mean().item()}
    share = float(y.mean())
    out["floor_pos"] = -m.log(1 / (1 + m.exp(-1)))           # y = 1: -log sigmoid(sigmoid(z)) >= -log sigmoid(1)
    out["floor_neg"] = m.log(2)                               # y = 0: -log(1 - sigmoid(s)), s > 0
    out["floor"] = share * out["floor_pos"] + (1 - share) * out["floor_neg"]
    out["positive_share"] = share

    class DropTwoLayer(tb.TwoLayer):                 # bug 3 needs a layer that differs between train and eval
        def __init__(self):
            super().__init__(2, 16)
            self.drop = torch.nn.Dropout(0.5)

        def forward(self, x):
            return self.out(self.drop(torch.relu(self.hidden(x)))).squeeze(-1)

    torch.manual_seed(0)
    model = DropTwoLayer().double()
    tb.train(model, Xt, yt, lr, steps)
    model.train()
    with torch.no_grad():
        acc_train_mode = [((model(Xt) > 0).double() == yt).double().mean().item() for _ in range(5)]
        model.eval()
        acc_eval = [((model(Xt) > 0).double() == yt).double().mean().item() for _ in range(2)]
    out["dropout"] = {"train_mode": acc_train_mode, "eval": acc_eval}
    buf = io.BytesIO()
    torch.save(tb.TwoLayer(2, 4), buf)                        # bug 4: the whole object is pickled
    buf.seek(0)
    try:
        torch.load(buf)
        out["load_error"] = None
    except Exception as e:                                    # torch >= 2.6 defaults to weights_only=True
        out["load_error"] = type(e).__name__
    with torch.enable_grad():                                 # bug 5: evaluation without no_grad keeps the graph
        o = model(Xt)
        out["logits_require_grad"] = bool(o.requires_grad)
        out["metric_requires_grad"] = bool((o > 0).double().mean().requires_grad)
    return out


def seed_spread(seeds=range(20), delta: float = 0.01) -> dict:
    """pytorch:a3: final loss of run_once over seeds; standard deviation, standard error, and the number of seeds per
    configuration needed before a difference `delta` between two unpaired configurations clears 1.96 standard errors,
    and has 80% power."""
    import statistics
    _, tb = _torch_parts()
    losses = [tb.run_once(s) for s in seeds]
    sd = statistics.stdev(losses)
    n = len(losses)
    return {"losses": losses, "mean": statistics.mean(losses), "sd": sd, "se": sd / math.sqrt(n),
            "z_one_seed": delta / sd, "se_diff20": sd * math.sqrt(2 / n),
            "n_sig": 2 * (1.96 * sd / delta) ** 2, "n_power": 2 * ((1.96 + 0.8416) * sd / delta) ** 2,
            "min": min(losses), "max": max(losses)}


# ---------------------------------------------------------------- training deep networks
def layernorm_rms(kind: str, depth: int = 50, width: int = 256, n: int = 1000, seed: int = 0,
                  layers=(1, 10, 50)) -> dict:
    """training-deep-nets:a1: the chapter's 50-layer ReLU experiment with nn.LayerNorm after every linear layer."""
    import torch
    from aiguide import deep_training as dt
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(n, width, generator=gen)
    ln = torch.nn.LayerNorm(width)                           # gamma = 1, beta = 0 at initialization
    out = {}
    with torch.no_grad():
        for layer in range(1, depth + 1):
            a = torch.relu(ln(a @ dt.init_weight(kind, width, gen).T))
            if layer in layers:
                out[layer] = a.pow(2).mean().sqrt().item()
    return out


def _default_init_mlp_cls():
    import torch
    from aiguide import deep_training as dt

    class DefaultInitMLP(dt.DeepMLP):
        """DeepMLP without the He re-initialization: every layer keeps the nn.Linear default."""

        def __init__(self, depth: int, width: int, residual: bool):
            torch.nn.Module.__init__(self)
            self.inp = torch.nn.Linear(2, width)
            self.blocks = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(depth))
            self.out = torch.nn.Linear(width, 1)
            self.residual = residual
            self.scale = 1 / math.sqrt(depth)
    return DefaultInitMLP


def train_deep_default(depth: int, residual: bool, optimizer: str = "sgd", steps: int = 300, seed: int = 0) -> float:
    """training-deep-nets:a2: train_deep of the chapter with the default nn.Linear initialization."""
    import torch
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    torch.manual_seed(seed)
    model = _default_init_mlp_cls()(depth, 32, residual)
    if optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(model(X), y).backward()
        opt.step()
    with torch.no_grad():
        return loss_fn(model(X), y).item()


def default_init_table(depths=(10, 30, 50)) -> dict:
    return {(opt, res, d): train_deep_default(d, res, opt) for opt in ("sgd", "adam") for res in (False, True)
            for d in depths}


def default_init_signal(depth: int = 50, seed: int = 0) -> dict:
    """At initialization (plain network): spread of the last hidden layer across the 400 inputs, its RMS, and the
    gradient norm of the first and the last block, for the default and the He initialization; and the entropy of the
    class prior, the loss of the best constant prediction."""
    import torch
    from aiguide import deep_training as dt
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    out = {}
    for name, cls in (("default", _default_init_mlp_cls()), ("he", dt.DeepMLP)):
        torch.manual_seed(seed)
        model = cls(depth, 32, False)
        h = model.inp(X)
        for b in model.blocks:
            h = torch.relu(b(h))
        torch.nn.BCEWithLogitsLoss()(model(X), y).backward()
        out[name] = {"spread": (h - h.mean(0)).pow(2).mean().sqrt().item(), "rms": h.pow(2).mean().sqrt().item(),
                     "grad_first": model.blocks[0].weight.grad.norm().item(),
                     "grad_last": model.blocks[-1].weight.grad.norm().item()}
    p = float(y.mean())
    out["prior_entropy"] = -(p * math.log(p) + (1 - p) * math.log(1 - p))
    return out


def augment_run(augment: str = "none", seed: int = 0, steps: int = 1000) -> tuple:
    """training-deep-nets:a3: regularized_run of the chapter with augment in {'none', 'rotate', 'scale'}; 'scale'
    multiplies each point by a factor drawn uniformly from [0.8, 1.2] at every step. Returns (test loss, test accuracy)."""
    import torch
    from torch import nn
    from aiguide import deep_training as dt
    Xtr, ytr = dt.noisy_circles(40, 100 + seed)
    Xte, yte = dt.noisy_circles(2000, 1)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Dropout(0.0),
                          nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.0), nn.Linear(128, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(steps):
        if augment == "rotate":
            X = dt.rotate(Xtr, gen)
        elif augment == "scale":
            X = Xtr * (0.8 + 0.4 * torch.rand(len(Xtr), 1, generator=gen))
        else:
            X = Xtr
        opt.zero_grad()
        loss_fn(model(X).squeeze(-1), ytr).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model(Xte).squeeze(-1)
        return loss_fn(z, yte).item(), ((z > 0).float() == yte).float().mean().item()


def augment_table(seeds=range(10)) -> dict:
    import statistics
    out = {}
    for name in ("none", "rotate", "scale"):
        runs = [augment_run(name, s) for s in seeds]
        acc = [r[1] for r in runs]
        out[name] = (statistics.mean(r[0] for r in runs), statistics.mean(acc), statistics.stdev(acc))
    return out


def scale_label_damage(noise: float = 0.25, lo: float = 0.8, hi: float = 1.2, grid: int = 4001) -> dict:
    """training-deep-nets:a3, theory: the band of radii a scaling can push across r = 0.7, the share of training points
    pushed across it, and the Bayes boundary and accuracy of the scaled (augmented) distribution."""
    from scipy.optimize import brentq
    from scipy.stats import norm
    s = lo + (hi - lo) * (np.arange(grid) + 0.5) / grid           # midpoint rule over the uniform factor

    def crossing(mu):
        a, b = np.minimum(0.7, 0.7 / s), np.maximum(0.7, 0.7 / s)
        return float(np.mean(norm.cdf((b - mu) / noise) - norm.cdf((a - mu) / noise)))

    def density(r, mu):                                          # density of s * r with r ~ N(mu, noise^2)
        return float(np.mean(norm.pdf(r / s, mu, noise) / s))

    boundary = brentq(lambda r: density(r, 0.4) - density(r, 1.0), 0.5, 0.9)
    acc = 0.5 * (norm.cdf((boundary - 0.4) / noise) + 1 - norm.cdf((boundary - 1.0) / noise))
    return {"band": (0.7 / hi, 0.7 / lo), "crossed": 0.5 * (crossing(0.4) + crossing(1.0)),
            "boundary": boundary, "boundary_acc": float(acc)}


# ---------------------------------------------------------------- CNN
def cnn_source_gap(cells=(2, 4, 8), n: int = 50, seeds=(0, 1, 2), source_contrast: float = 0.25,
                   contrast: float = 0.15) -> dict:
    """cnn-vision:a2: pretrain SmallCNN (max pooling, 10 epochs) on 8000 P03-like images with texture `cells` and
    defect contrast 0.25, then linear probe and fine-tune on n labelled P03 images (the protocol of
    transfer_experiment). Mean test AUC over seeds. cells = 4 is the chapter's related source."""
    import copy
    import torch
    from sklearn.metrics import roc_auc_score
    from aiguide.datasets import p03_surfaces
    (Xp, yp, _), (Xt, yt, _) = cnn.p03_split(contrast)
    Tt = cnn.standardize(Xt)
    out = {}
    for c in cells:
        Xs, ys, _, _ = p03_surfaces(n=8000, seed=3000, contrast=source_contrast, cells=c)
        torch.manual_seed(0)
        base = cnn.train(cnn.SmallCNN(n_classes=2, pool="max"), cnn.standardize(Xs), torch.as_tensor(ys), epochs=10, seed=0)
        res = {"probe": [], "finetune": []}
        for seed in seeds:
            idx = np.random.default_rng(100 + seed).choice(len(Xp), n, replace=False)
            X, y = cnn.standardize(Xp[idx]), torch.as_tensor(yp[idx])
            epochs = max(10, 4000 // n)
            for key, frozen in (("probe", True), ("finetune", False)):
                torch.manual_seed(seed)
                m = copy.deepcopy(base)
                m.head = torch.nn.Linear(32, 2)
                params = m.head.parameters() if frozen else None
                m = cnn.train(m, X, y, epochs=epochs, seed=seed, params=params)
                res[key].append(roc_auc_score(yt, cnn.predict_proba(m, Tt)[:, 1]))
        out[c] = {k: float(np.mean(v)) for k, v in res.items()}
    return out


def p03_spots(n: int, seed: int, radius: float, contrast: float = 0.15, size: int = 32, cells: int = 8):
    """cnn-vision:a3: the P03 texture of aiguide.datasets.p03_surfaces with only dark spots of a fixed radius."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    grid = np.linspace(0, cells - 1, size)
    i0 = np.clip(grid.astype(int), 0, cells - 2)
    t = (grid - i0)[:, None]
    images = np.empty((n, size, size), np.float32)
    labels = np.zeros(n, np.int64)
    for i in range(n):
        g = rng.standard_normal((cells, cells)).astype(np.float32)
        rows = g[i0] * (1 - t) + g[i0 + 1] * t
        field = rows[:, i0] * (1 - t.T) + rows[:, i0 + 1] * t.T
        img = 0.5 + 0.08 * field + 0.04 * rng.standard_normal((size, size)).astype(np.float32)
        if rng.random() < 0.5:
            cx, cy = rng.uniform(radius + 1, size - radius - 1, 2)
            img = img - contrast * ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius)
            labels[i] = 1
        images[i] = np.clip(img, 0, 1)
    return images, labels


def pooling_by_radius(radii=(1, 2, 3, 4, 5, 6), n_train: int = 1000, n_test: int = 2000, seeds=(0, 1, 2),
                      contrast: float = 0.15) -> dict:
    """cnn-vision:a3: mean test AUC of SmallCNN with global average and global max pooling (15 epochs, as in
    pooling_experiment), and the mean share of pixels covered by a spot, for each spot radius."""
    import torch
    from sklearn.metrics import roc_auc_score
    out = {}
    for r in radii:
        X, y = p03_spots(n_train, 2027, r, contrast)
        Xt, yt = p03_spots(n_test, 2028, r, contrast)
        T = cnn.standardize(Xt)
        aucs = {}
        for pool in ("avg", "max"):
            vals = []
            for seed in seeds:
                torch.manual_seed(seed)
                m = cnn.train(cnn.SmallCNN(pool=pool), cnn.standardize(X), torch.as_tensor(y), epochs=15, seed=seed)
                vals.append(roc_auc_score(yt, cnn.predict_proba(m, T)[:, 1]))
            aucs[pool] = float(np.mean(vals))
        yy, xx = np.mgrid[0:32, 0:32]
        area = float(np.mean([((xx - c) ** 2 + (yy - c) ** 2 <= r * r).sum() for c in np.linspace(r + 1, 31 - r - 1, 9)]))
        out[r] = {**aucs, "pixels": area, "share": area / 1024}
    return out


# ---------------------------------------------------------------- sequence models
def _buggy_recall_net(hidden: int = 16):
    """RecallNet('lstm') with the engineer's line: bias_ih_l0.data[:hidden] = 3.0 (block 0 is the input gate)."""
    net = sequences.RecallNet("lstm", hidden)
    net.rnn.bias_ih_l0.data[:hidden] = 3.0
    return net


def forget_gate_ok(lstm, hidden: int, min_gate: float = 0.9) -> bool:
    """The test that catches the bug: every forget gate (block 1 of bias_ih + bias_hh) starts above min_gate."""
    import torch
    b = lstm.bias_ih_l0.detach() + lstm.bias_hh_l0.detach()
    return bool((torch.sigmoid(b[hidden:2 * hidden]) > min_gate).all())


def _gradient_ratio_of(rnn, T: int) -> float:
    """Same measurement as sequences.gradient_ratio, for a given recurrent layer."""
    import torch
    x = torch.randn(256, T, 4, generator=torch.Generator().manual_seed(1)).requires_grad_()
    h, _ = rnn(x)
    h[:, -1].sum().backward()
    norms = x.grad.norm(dim=2).mean(0)
    return (norms[0] / norms[-1]).item()


def lstm_bias_bug(T_train: int = 30, seeds=(0, 1), hidden: int = 16, steps: int = 1500) -> dict:
    """sequence-models:a1: cell-path factors for T = 200, gradient ratios at initialization (T = 30) and recall accuracy
    (T = 30) of the buggy initialization, against the default and the intended forget bias 3."""
    import torch
    import torch.nn.functional as F
    out = {"factor_bug_200": sequences.sigmoid(0.0) ** 199, "factor_ok_200": sequences.sigmoid(3.0) ** 199,
           "input_gate_bug": sequences.sigmoid(3.0)}
    with sequences.one_thread():
        torch.manual_seed(0)
        nets = {"default": sequences.RecallNet("lstm", hidden)}
        torch.manual_seed(0)
        nets["bug"] = _buggy_recall_net(hidden)
        torch.manual_seed(0)
        nets["fixed"] = sequences.RecallNet("lstm", hidden, 3.0)
        out["ratio"] = {k: _gradient_ratio_of(v.rnn, T_train) for k, v in nets.items()}
        out["test_passes"] = {k: forget_gate_ok(v.rnn, hidden) for k, v in nets.items()}
        acc = []
        for seed in seeds:                                    # train_recall's loop with the buggy network
            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed)
            model = _buggy_recall_net(hidden)
            opt = torch.optim.Adam(model.parameters(), lr=0.01)
            for _ in range(steps):
                x, y = sequences.recall_batch(64, T_train, g)
                loss = F.cross_entropy(model(x), y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            x, y = sequences.recall_batch(2000, T_train, torch.Generator().manual_seed(10_000 + seed))
            with torch.no_grad():
                acc.append((model(x).argmax(1) == y).float().mean().item())
        out["bug_acc"] = acc
    return out


def _seq2seq_variants():
    import torch
    from torch import nn

    class FlippedSource(sequences.Seq2Seq):
        """The encoder reads the source right to left; the target is unchanged (so the output copies the order read)."""

        def encode(self, x):
            return super().encode(x.flip(1))

    class BiEncoder(sequences.Seq2Seq):
        """Attention model with a bidirectional GRU encoder: H_j = [forward_j; backward_j] (2h numbers); the decoder
        starts from the forward final state, as in the chapter's model."""

        def __init__(self, hidden: int = 64, emb: int = 32):
            super().__init__(True, hidden, emb)
            self.enc = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
            self.dec = nn.GRUCell(emb + 2 * hidden, hidden)
            self.Ua = nn.Linear(2 * hidden, hidden, bias=False)
            self.out = nn.Linear(3 * hidden, sequences.DIGITS)

        def encode(self, x):
            H, s = self.enc(self.src(x))
            return H, s[0], self.Ua(H)

    return {"flipped": lambda: FlippedSource(False), "bidirectional": lambda: BiEncoder()}


def train_seq2seq_variant(variant: str, steps: int = 3000, seed: int = 0, lengths=(3, 20)):
    """sequences.train_reverse with another model (same seeds, batches, optimizer and clipping)."""
    import torch
    with sequences.one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = _seq2seq_variants()[variant]()
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(steps):
            L = int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=g))
            x, y = sequences.reverse_batch(64, L, g)
            loss = sequences.teacher_forcing_loss(model, x, y, sequences.BOS)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def seq2seq_variant_table(variant: str, seeds=(0, 1)) -> dict:
    """sequence-models:a2 ('flipped') and a3 ('bidirectional'): evaluate_reverse averaged over seeds, per length."""
    models = [train_seq2seq_variant(variant, seed=s) for s in seeds]
    out = {}
    for L in sequences.REVERSE_L:
        evals = [sequences.evaluate_reverse(m, L) for m in models]
        out[L] = {k: sum(e[k] for e in evals) / len(evals) for k in evals[0]}
    return out


# ---------------------------------------------------------------- representation learning
def cross_model_retrieval(n: int = 2000, d: int = 8) -> dict:
    """representation-learning:a1: two SGNS runs (the chapter's two_runs setting) as the 'old' and the 'new' model.
    precision@4 when queries and index come from the same model, from different models, and after Procrustes."""
    W0 = embeddings.train_sgns(embeddings.topic_corpus(n, 0), d=d, epochs=10, seed=0)[0]
    W1 = embeddings.train_sgns(embeddings.topic_corpus(n, 0), d=d, epochs=10, seed=1)[0]

    def p_at_4(Q, I):
        Qn, In = embeddings.unit_rows(Q), embeddings.unit_rows(I)
        S = Qn @ In.T
        hits = 0
        for i in embeddings.TOPIC_OF:
            order = [j for j in np.argsort(-S[i], kind="stable") if j != i][:4]
            hits += sum(embeddings.TOPIC_OF.get(j) == embeddings.TOPIC_OF[i] for j in order)
        return hits / (4 * len(embeddings.TOPIC_OF))

    R = embeddings.procrustes(W0, W1)
    return {"same_old": p_at_4(W0, W0), "same_new": p_at_4(W1, W1), "mixed": p_at_4(W1, W0),
            "aligned": p_at_4(W1 @ R, W0), "chance": 4 / 23}


def sgns_alpha(n: int = 20000, alpha: float = 0.75, k: int = 5, seed: int = 0) -> dict:
    """representation-learning:a2: SGNS (train_sgns, as in sgns_fidelity) against PMI - ln k and against the smoothed
    target; mean residual against PMI - ln k by context type; the exact shift ln(P(c) / P_n(c)) of each type."""
    E = embeddings
    W, C, _ = E.train_sgns(E.topic_corpus(n, seed), d=8, k=k, alpha=alpha, seed=seed)
    pmi_true, marginal = E.population_pmi()
    noise = marginal ** alpha / (marginal ** alpha).sum()
    targets = {"pmi": pmi_true - math.log(k), "smoothed": pmi_true + np.log(marginal / noise)[None, :] - math.log(k)}
    dot = W @ C.T
    out = {name: {"mae": float(np.abs(dot - t).mean()), "corr": float(np.corrcoef(dot.ravel(), t.ravel())[0, 1])}
           for name, t in targets.items()}
    func = [E.IDX[f] for f in E.FUNCTION_WORDS]
    cont = [i for i in range(len(E.VOCAB)) if i not in func]
    resid = dot - targets["pmi"]
    out["resid_function"] = float(resid[:, func].mean())
    out["resid_content"] = float(resid[:, cont].mean())
    out["shift_function"] = float(np.log(marginal[func[0]] / noise[func[0]]))
    out["shift_content"] = float(np.log(marginal[cont[0]] / noise[cont[0]]))
    out["p_function"], out["p_content"] = float(marginal[func[0]]), float(marginal[cont[0]])
    out["pn_function"], out["pn_content"] = float(noise[func[0]]), float(noise[cont[0]])
    return out


def leaky_views(n: int, gen, style_sd: float = 2.0, jitter: float = 0.1):
    """representation-learning:a3: two_views with one style draw shared by both views."""
    import torch
    c = torch.randn(n, 2, generator=gen)
    style = style_sd * torch.randn(n, 2, generator=gen)
    views = [torch.cat([c + jitter * torch.randn(n, 2, generator=gen), style], 1) for _ in range(2)]
    return views[0], views[1], c


def contrastive_leak(steps: int = 2000, batch: int = 256, tau: float = 0.1, seed: int = 0) -> dict:
    """Train train_contrastive's linear encoder on leaky views; content share and linear-probe accuracy measured exactly
    as in pca_vs_contrastive (4000 fresh points of the original generator, seed 123), next to the chapter's encoder."""
    import torch
    from sklearn.linear_model import LogisticRegression
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    enc = torch.nn.Linear(4, 2, bias=False)
    opt = torch.optim.Adam(enc.parameters(), lr=0.01)
    for _ in range(steps):
        x1, x2, _ = leaky_views(batch, g)
        loss = embeddings.info_nce(enc(x1), enc(x2), tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
    W_leak = enc.weight.detach()
    ge = torch.Generator().manual_seed(123)
    x, _, c = embeddings.two_views(4000, ge)
    y = (c[:, 0] > 0).long().numpy()
    out = {}
    for name, W in (("leak", W_leak), ("chapter", embeddings.train_contrastive())):
        Z = (x @ W.T).numpy()
        out[name] = (embeddings.content_share(W), LogisticRegression().fit(Z[:3000], y[:3000]).score(Z[3000:], y[3000:]))
    return out


# ---------------------------------------------------------------- generative models
def repetition_check(n: int = 5000, distinct: int = 50, jitter: float = 0.01, seed: int = 0) -> dict:
    """generative-models:a1: a 'model' that repeats `distinct` training points with a little jitter, next to fresh data:
    sample metrics, and the mean distance from each sample to its nearest other sample (low = repeated samples)."""
    from aiguide import generative as G
    train = G.ring(n, seed)
    rng = np.random.default_rng(seed + 11)
    rep = train[rng.choice(distinct, n)] + jitter * rng.normal(size=(n, 2))
    fresh = G.ring(n, seed + 3)

    def nn_self(S):
        d = np.sqrt(((S[:, None, :] - S[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return float(d.min(1).mean())

    return {"repeat": {**G.sample_metrics(rep, train), "nn_self": nn_self(rep)},
            "fresh": {**G.sample_metrics(fresh, train), "nn_self": nn_self(fresh)}}


def gan_discrete(noise_sd: float = 0.1, steps: int = 6000, lr: float = 2e-4, batch: int = 256, n_train: int = 5000,
                 seed: int = 0) -> dict:
    """generative-models:a2: gan_ring of the chapter with latent z = (one-hot of 8 values, noise_sd * N(0, I_2)).
    Sample metrics, the cluster each discrete value maps to, and the within-cluster spread of the good samples."""
    import torch
    from aiguide import generative as G

    def latent(m, code=None):
        k = torch.randint(0, 8, (m,)) if code is None else torch.full((m,), code)
        return torch.cat([torch.nn.functional.one_hot(k, 8).float(), noise_sd * torch.randn(m, 2)], 1)

    train = G.ring(n_train, 0)
    with G.one_thread():
        torch.manual_seed(seed)
        gen, disc = G.mlp(10, 2), G.mlp(2, 1)
        og = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
        od = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
        Xt = torch.tensor(train, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            x = Xt[torch.randint(0, len(Xt), (batch,), generator=g)]
            ld, _ = G.gan_losses(disc, gen, x, latent(batch))
            od.zero_grad()
            ld.backward()
            od.step()
            _, lg = G.gan_losses(disc, gen, x, latent(batch))
            og.zero_grad()
            lg.backward()
            og.step()
        with torch.no_grad():
            S = gen(latent(5000)).numpy().astype(float)
            codes = []
            for k in range(8):
                Sk = gen(latent(500, k)).numpy().astype(float)
                d = np.sqrt(((Sk[:, None] - G.CENTERS[None]) ** 2).sum(-1))
                codes.append(int(np.bincount(d.argmin(1), minlength=8).argmax()))
    d = np.sqrt(((S[:, None] - G.CENTERS[None]) ** 2).sum(-1))
    good = d.min(1) < 3 * G.SIGMA
    offsets = S[good] - G.CENTERS[d.argmin(1)[good]]
    return {**G.sample_metrics(S, train), "codes": codes, "distinct_clusters": len(set(codes)),
            "spread": float(offsets.std())}


def gan_discrete_summary(noise_sds=(0.1, 1.0), seeds=range(5)) -> dict:
    out = {}
    for sd in noise_sds:
        runs = [gan_discrete(sd, seed=s) for s in seeds]
        out[sd] = {"quality": [r["quality"] for r in runs], "modes": [r["modes"] for r in runs],
                   "distinct": [r["distinct_clusters"] for r in runs], "spread": [r["spread"] for r in runs],
                   "nn_train": [r["nn_train"] for r in runs]}
    return out


def ddpm_steps(Ts=(20, 50, 200, 1000), steps: int = 8000, lr: float = 2e-3, seed: int = 0) -> dict:
    """generative-models:a3: ddpm_ring with T steps and a linear beta schedule from 1e-4 to beta_max, beta_max chosen so
    that alpha_bar_T equals the chapter's value for T = 200 (beta up to 0.05). Sample metrics; sampling costs T network
    evaluations per sample."""
    from scipy.optimize import brentq
    from aiguide import generative as G
    target = float(np.prod(1 - np.linspace(1e-4, 0.05, 200)))
    train = G.ring(5000, seed)
    out = {"target": target}
    for T in Ts:
        bmax = brentq(lambda b: float(np.sum(np.log1p(-np.linspace(1e-4, b, T)))) - math.log(target), 1e-4, 0.9)
        betas = np.linspace(1e-4, bmax, T)
        with G.one_thread():
            net, _, _ = G.ddpm_train(train, T, betas, steps, lr, 256, seed)
            S = G.ddpm_sample(net, betas, 5000, 2, seed)
        out[T] = {"beta_max": bmax, "alpha_bar_T": float(np.prod(1 - betas)), **G.sample_metrics(S, train)}
    return out
