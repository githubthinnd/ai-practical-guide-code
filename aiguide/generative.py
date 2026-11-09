"""Deep generative models (chapter: Deep Generative Models).

Every experiment has a known answer. The two-dimensional "ring" data set is a mixture of eight Gaussians whose density is
known, so sample quality, mode coverage and the true entropy are computable; a linear VAE is compared with the closed-form
maximum likelihood of probabilistic PCA; gradient-estimator variances, the optimal GAN discriminator and the optimal
diffusion denoiser for Gaussian data are known in closed form. Requires numpy and torch (one CPU thread).
"""
import math
from contextlib import contextmanager

import numpy as np


# ---------------------------------------------- listings
def gaussian_kl(mu, logvar):
    """KL( N(mu, diag exp(logvar)) || N(0, I) ) per row."""
    return 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(-1)


def vae_loss(x, enc, dec, log_sx):
    """Negative ELBO of a Gaussian VAE (mean over the batch)
    with one reparameterized sample z = mu + sigma * eps."""
    import torch
    mu, logvar = enc(x).chunk(2, dim=-1)
    z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
    xm = dec(z)
    rec = (0.5 * ((x - xm) / log_sx.exp()) ** 2 + log_sx
           + 0.5 * math.log(2 * math.pi)).sum(-1)
    return (rec + gaussian_kl(mu, logvar)).mean()


def gan_losses(D, G, x, z):
    """Discriminator loss and non-saturating generator loss."""
    import torch.nn.functional as F
    fake = G(z)
    d_real, d_fake = D(x), D(fake.detach())
    loss_d = (F.softplus(-d_real) + F.softplus(d_fake)).mean()
    loss_g = F.softplus(-D(fake)).mean()       # -log D(G(z))
    return loss_d, loss_g


def ddpm_loss(eps_net, x0, alpha_bar):
    """Simplified DDPM objective: predict the noise added to x0
    at a random step t, with q(x_t | x_0) in closed form."""
    import torch
    t = torch.randint(0, len(alpha_bar), (len(x0),))
    ab = alpha_bar[t].unsqueeze(-1)
    eps = torch.randn_like(x0)
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    return ((eps - eps_net(xt, t)) ** 2).sum(-1).mean()


# ---------------------------------------------- the ring data set
FIG_N = 150                                      # samples per panel of the figure
CENTERS = np.array([[2 * math.cos(k * math.pi / 4), 2 * math.sin(k * math.pi / 4)] for k in range(8)])
SIGMA = 0.15


def ring(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return CENTERS[rng.integers(0, 8, n)] + SIGMA * rng.normal(size=(n, 2))


def ring_logpdf(X) -> np.ndarray:
    d2 = ((X[:, None, :] - CENTERS[None]) ** 2).sum(-1)
    lp = -d2 / (2 * SIGMA ** 2) - math.log(2 * math.pi * SIGMA ** 2) - math.log(8)
    m = lp.max(1)
    return m + np.log(np.exp(lp - m[:, None]).sum(1))


def true_entropy(n: int = 200000, seed: int = 12345) -> float:
    """Differential entropy of the ring in nats, by Monte Carlo on the exact density."""
    return float(-ring_logpdf(ring(n, seed)).mean())


def frechet(A, B) -> float:
    """Frechet distance between Gaussians fitted to two samples (the formula behind FID)."""
    from scipy.linalg import sqrtm
    ma, mb = A.mean(0), B.mean(0)
    Ca, Cb = np.cov(A.T), np.cov(B.T)
    s = sqrtm(Ca @ Cb).real
    return float(((ma - mb) ** 2).sum() + np.trace(Ca + Cb - 2 * s))


def sample_metrics(S, train=None, seed: int = 0) -> dict:
    """Quality: share of samples within 3 sigma of a center. Modes: centers receiving at least 2% of all samples among the
    good ones. Frechet distance to fresh data. If `train` is given, mean distance to the nearest training point."""
    d = np.sqrt(((S[:, None, :] - CENTERS[None]) ** 2).sum(-1))
    near, dist = d.argmin(1), d.min(1)
    good = dist < 3 * SIGMA
    counts = np.bincount(near[good], minlength=8)
    out = {"quality": float(good.mean()), "modes": int((counts >= 0.02 * len(S)).sum()),
           "frechet": frechet(S, ring(len(S), seed + 99))}
    if train is not None:
        out["nn_train"] = float(np.sqrt(((S[:, None, :] - train[None]) ** 2).sum(-1)).min(1).mean())
    return out


@contextmanager
def one_thread():
    import torch
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def mlp(i, o, h=128, layers=3):
    from torch import nn
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    return nn.Sequential(*mods, nn.Linear(d, o))


# ---------------------------------------------- 2.1 the ELBO and the KL term by hand
def kl_example(mu: float = 0.5, sd: float = 0.8) -> float:
    return 0.5 * (mu ** 2 + sd ** 2 - 1 - math.log(sd ** 2))


# ---------------------------------------------- 2.2 reparameterization versus score function
def gradient_estimators(mu: float = 1.0, n: int = 1_000_000, seed: int = 0) -> dict:
    """d/dmu E_{z ~ N(mu, 1)}[z^2] = 2 mu. Score-function estimator z^2 (z - mu), variance mu^4 + 18 mu^2 + 15 - 4 mu^2;
    reparameterized estimator 2 (mu + eps), variance 4. Monte Carlo means and variances against the exact values."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=n)
    z = mu + eps
    sf = z ** 2 * eps
    rp = 2 * z
    return {"true": 2 * mu, "sf_mean": float(sf.mean()), "sf_var": float(sf.var()), "rp_mean": float(rp.mean()),
            "rp_var": float(rp.var()), "sf_var_exact": mu ** 4 + 14 * mu ** 2 + 15, "rp_var_exact": 4.0}


# ---------------------------------------------- 2. a linear VAE against probabilistic PCA
def ppca_data(n: int = 2000, d: int = 5, q: int = 2, noise: float = 0.5, seed: int = 0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(d, q))
    return rng.normal(size=(n, q)) @ W.T + noise * rng.normal(size=(n, d))


def ppca_loglik(X, q: int = 2) -> float:
    """Maximum log-likelihood per point of probabilistic PCA (Tipping and Bishop): closed form from the eigenvalues of the
    sample covariance, sigma^2 = mean of the discarded eigenvalues."""
    n, d = X.shape
    S = np.cov(X.T, bias=True)
    lam = np.sort(np.linalg.eigvalsh(S))[::-1]
    s2 = lam[q:].mean()
    logdet = np.log(lam[:q]).sum() + (d - q) * math.log(s2)
    return float(-0.5 * (d * math.log(2 * math.pi) + logdet + d))


def gaussian_marginal_loglik(X, W, b, s2) -> float:
    """Exact log-likelihood per point of x = W z + b + noise, z ~ N(0, I), noise ~ N(0, s2 I)."""
    d = X.shape[1]
    C = W @ W.T + s2 * np.eye(d)
    diff = X - b
    sign, logdet = np.linalg.slogdet(C)
    quad = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(C), diff)
    return float(np.mean(-0.5 * (d * math.log(2 * math.pi) + logdet + quad)))


def linear_vae(steps: int = 6000, lr: float = 1e-2, batch: int = 256, seed: int = 0) -> dict:
    """Linear encoder and decoder, learned isotropic decoder variance. Final ELBO per point (full data, 64 samples), the
    exact marginal log-likelihood of the learned decoder, and the pPCA maximum."""
    import torch
    from torch import nn
    X = ppca_data()
    with one_thread():
        torch.manual_seed(seed)
        enc, dec = nn.Linear(5, 4), nn.Linear(2, 5)
        log_sx = nn.Parameter(torch.zeros(()))
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + [log_sx], lr=lr)
        Xt = torch.tensor(X, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            idx = torch.randint(0, len(Xt), (batch,), generator=g)
            loss = vae_loss(Xt[idx], enc, dec, log_sx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            elbo = -float(np.mean([vae_loss(Xt, enc, dec, log_sx).item() for _ in range(64)]))
            W, b = dec.weight.numpy().astype(float), dec.bias.numpy().astype(float)
            s2 = float(torch.exp(2 * log_sx))
    return {"elbo": elbo, "marginal": gaussian_marginal_loglik(X, W, b, s2), "ppca": ppca_loglik(X), "s2": s2,
            "s2_ppca": float(np.sort(np.linalg.eigvalsh(np.cov(X.T, bias=True)))[:3].mean())}


# ---------------------------------------------- 2. a VAE on the ring
def vae_ring(steps: int = 8000, lr: float = 2e-3, batch: int = 256, n_train: int = 5000, seed: int = 0) -> dict:
    """MLP encoder and decoder, 2-D latent, learned isotropic decoder variance. Test ELBO, an importance-sampled estimate
    of the test log-likelihood (K = 200), and metrics of samples (decoder means and full samples with decoder noise)."""
    import torch
    train, test = ring(n_train, seed), ring(5000, seed + 1)
    with one_thread():
        torch.manual_seed(seed)
        enc, dec = mlp(2, 4), mlp(2, 2)
        log_sx = torch.nn.Parameter(torch.tensor(-1.0))
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + [log_sx], lr=lr)
        Xt = torch.tensor(train, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            loss = vae_loss(Xt[torch.randint(0, len(Xt), (batch,), generator=g)], enc, dec, log_sx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            Te = torch.tensor(test, dtype=torch.float32)
            elbo = -float(np.mean([vae_loss(Te, enc, dec, log_sx).item() for _ in range(20)]))
            mu, logvar = enc(Te).chunk(2, dim=-1)
            K, sd = 200, (0.5 * logvar).exp()
            z = mu + sd * torch.randn(K, *mu.shape)
            xm = dec(z)
            sx = log_sx.exp()
            log_px_z = (-0.5 * ((Te - xm) / sx) ** 2 - log_sx - 0.5 * math.log(2 * math.pi)).sum(-1)
            log_pz = (-0.5 * z ** 2 - 0.5 * math.log(2 * math.pi)).sum(-1)
            log_q = (-0.5 * ((z - mu) / sd) ** 2 - torch.log(sd) - 0.5 * math.log(2 * math.pi)).sum(-1)
            iw = torch.logsumexp(log_px_z + log_pz - log_q, 0) - math.log(K)
            zs = torch.randn(5000, 2)
            means = dec(zs).numpy().astype(float)
            full = means + float(sx) * np.random.default_rng(seed).normal(size=means.shape)
    return {"elbo": elbo, "iw_loglik": float(iw.mean()), "sx": float(sx), "mean_samples": sample_metrics(means, train),
            "full_samples": sample_metrics(full, train), "fig": np.round(means[:FIG_N], 2).tolist()}


# ---------------------------------------------- 3. the optimal discriminator, in one dimension
def optimal_discriminator(n: int = 200000, seed: int = 0) -> dict:
    """p_data = N(0, 1), p_g = N(1, 1): D*(x) = p_data / (p_data + p_g) = sigmoid(0.5 - x). A logistic discriminator trained
    on samples recovers (w, b); the value of the game at D* equals -log 4 + 2 JS(p_data, p_g)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    xr, xf = rng.normal(0, 1, n), rng.normal(1, 1, n)
    m = LogisticRegression(C=1e6).fit(np.r_[xr, xf][:, None], np.r_[np.ones(n), np.zeros(n)])
    x = np.linspace(-12, 13, 500001)
    pd_, pg = np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi), np.exp(-(x - 1) ** 2 / 2) / math.sqrt(2 * math.pi)
    dx = x[1] - x[0]
    mix = 0.5 * (pd_ + pg)
    js = 0.5 * np.sum(pd_ * np.log(pd_ / mix)) * dx + 0.5 * np.sum(pg * np.log(pg / mix)) * dx
    dstar = pd_ / (pd_ + pg)
    value = np.sum(pd_ * np.log(dstar)) * dx + np.sum(pg * np.log(1 - dstar)) * dx
    return {"w": float(m.coef_[0, 0]), "b": float(m.intercept_[0]), "js": float(js), "value": float(value),
            "minus_log4": -math.log(4)}


# ---------------------------------------------- 3. a GAN on the ring
def gan_ring(steps: int = 6000, lr: float = 2e-4, batch: int = 256, n_train: int = 5000, seeds: int = 5,
             checkpoints=(500, 1500, 3000, 6000)) -> dict:
    """Non-saturating GAN with MLP generator (2-D noise) and discriminator, Adam (0.5, 0.999). Sample metrics at
    checkpoints for each seed."""
    import torch
    train = ring(n_train, 0)
    out = {}
    with one_thread():
        for s in range(seeds):
            torch.manual_seed(s)
            G, D = mlp(2, 2), mlp(2, 1)
            og = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
            od = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
            Xt = torch.tensor(train, dtype=torch.float32)
            g = torch.Generator().manual_seed(s)
            for it in range(1, steps + 1):
                x = Xt[torch.randint(0, len(Xt), (batch,), generator=g)]
                ld, lg = gan_losses(D, G, x, torch.randn(batch, 2))
                od.zero_grad()
                ld.backward()
                od.step()
                _, lg = gan_losses(D, G, x, torch.randn(batch, 2))
                og.zero_grad()
                lg.backward()
                og.step()
                if it in checkpoints:
                    with torch.no_grad():
                        S = G(torch.randn(5000, 2)).numpy().astype(float)
                    out[(s, it)] = sample_metrics(S, train)
                    if s == 0 and it == steps:
                        out["fig"] = np.round(S[:FIG_N], 2).tolist()
    return out


# ---------------------------------------------- 4. diffusion
def ddpm_schedule(T: int = 1000, beta1: float = 1e-4, betaT: float = 0.02):
    betas = np.linspace(beta1, betaT, T)
    return betas, np.cumprod(1 - betas)


def forward_example() -> dict:
    """alpha_bar_t of the linear schedule of Ho et al. (T = 1000) at a few steps, and the mean and standard deviation of
    q(x_t | x_0 = 2)."""
    _, ab = ddpm_schedule()
    return {t: (float(ab[t - 1]), float(math.sqrt(ab[t - 1]) * 2), float(math.sqrt(1 - ab[t - 1]))) for t in (1, 100, 500, 1000)}


class EpsNet:
    """MLP noise predictor taking (x_t, t / T) with a small sinusoidal time embedding."""

    def __init__(self, dim: int, T: int):
        import torch
        self.T = T
        self.net = mlp(dim + 8, dim)
        self.freqs = torch.tensor([1.0, 2.0, 4.0, 8.0]) * math.pi

    def __call__(self, xt, t):
        import torch
        tt = (t.float() / self.T).unsqueeze(-1) * self.freqs
        return self.net(torch.cat([xt, torch.sin(tt), torch.cos(tt)], -1))

    def parameters(self):
        return self.net.parameters()


def ddpm_train(X, T: int, betas, steps: int, lr: float, batch: int, seed: int):
    import torch
    torch.manual_seed(seed)
    ab = torch.tensor(np.cumprod(1 - betas), dtype=torch.float32)
    net = EpsNet(X.shape[1], T)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        loss = ddpm_loss(net, Xt[torch.randint(0, len(Xt), (batch,), generator=g)], ab)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return net, ab, losses


def ddpm_sample(net, betas, n: int, dim: int, seed: int):
    import torch
    torch.manual_seed(seed + 7)
    alphas = 1 - betas
    ab = np.cumprod(alphas)
    x = torch.randn(n, dim)
    with torch.no_grad():
        for t in range(len(betas) - 1, -1, -1):
            eps = net(x, torch.full((n,), t))
            x = (x - betas[t] / math.sqrt(1 - ab[t]) * eps) / math.sqrt(alphas[t])
            if t > 0:
                x = x + math.sqrt(betas[t]) * torch.randn_like(x)
    return x.numpy().astype(float)


def ddpm_gaussian(s: float = 2.0, T: int = 200, steps: int = 4000, seed: int = 0) -> dict:
    """1-D data N(0, s^2): the optimal noise predictor is E[eps | x_t] = sqrt(1 - ab) x_t / (ab s^2 + 1 - ab), with minimal
    loss E_t[1 - (1 - ab) / (ab s^2 + 1 - ab)]. Compare the trained network's loss and predictions with it."""
    import torch
    betas = np.linspace(1e-4, 0.05, T)
    ab = np.cumprod(1 - betas)
    X = np.random.default_rng(seed).normal(0, s, (20000, 1))
    with one_thread():
        net, abt, _ = ddpm_train(X, T, betas, steps, 2e-3, 256, seed)
        opt_loss = float(np.mean(1 - (1 - ab) / (ab * s * s + 1 - ab)))
        torch.manual_seed(seed + 1)
        x0 = torch.tensor(np.random.default_rng(seed + 1).normal(0, s, (50000, 1)), dtype=torch.float32)
        losses = [ddpm_loss(net, x0, abt).item() for _ in range(5)]
        t = torch.full((201,), 100)
        xt = torch.linspace(-3, 3, 201).unsqueeze(-1)
        with torch.no_grad():
            pred = net(xt, t).numpy()[:, 0]
        a = ab[100]
        best = math.sqrt(1 - a) * xt.numpy()[:, 0] / (a * s * s + 1 - a)
    return {"opt_loss": opt_loss, "net_loss": float(np.mean(losses)), "max_err_t100": float(np.abs(pred - best).max()),
            "slope_t100": float(math.sqrt(1 - a) / (a * s * s + 1 - a))}


def ddpm_ring(T: int = 200, steps: int = 8000, lr: float = 2e-3, batch: int = 256, n_train: int = 5000, seed: int = 0) -> dict:
    train = ring(n_train, seed)
    betas = np.linspace(1e-4, 0.05, T)
    with one_thread():
        net, _, losses = ddpm_train(train, T, betas, steps, lr, batch, seed)
        S = ddpm_sample(net, betas, 5000, 2, seed)
    return {"metrics": sample_metrics(S, train), "alpha_bar_T": float(np.prod(1 - betas)), "fig": np.round(S[:FIG_N], 2).tolist(),
            "loss_last": float(np.mean(losses[-500:]))}


# ---------------------------------------------- 5. an autoregressive model with exact likelihood
def autoregressive_ring(bins: int = 32, alpha: float = 0.5, n_train: int = 5000, seed: int = 0) -> dict:
    """p(x1) p(x2 | x1) on a bins x bins grid over [-3, 3]^2 by smoothed counting, with uniform density inside a cell. Exact
    test negative log-likelihood (nats per point) against the true entropy, and metrics of samples."""
    train, test = ring(n_train, seed), ring(20000, seed + 1)
    edges = np.linspace(-3, 3, bins + 1)
    w = edges[1] - edges[0]
    idx = lambda X: np.clip(((X + 3) / w).astype(int), 0, bins - 1)
    a = idx(train)
    c1 = np.bincount(a[:, 0], minlength=bins) + alpha
    c12 = np.zeros((bins, bins)) + alpha
    np.add.at(c12, (a[:, 0], a[:, 1]), 1)
    p1 = c1 / c1.sum()
    p21 = c12 / c12.sum(1, keepdims=True)
    b = idx(test)
    nll = float(-np.mean(np.log(p1[b[:, 0]]) + np.log(p21[b[:, 0], b[:, 1]])) + 2 * math.log(w))
    rng = np.random.default_rng(seed + 2)
    s1 = rng.choice(bins, 5000, p=p1)
    s2 = np.array([rng.choice(bins, p=p21[i]) for i in s1])
    S = np.c_[edges[s1], edges[s2]] + w * rng.random((5000, 2))
    return {"nll": nll, "entropy": true_entropy(), "metrics": sample_metrics(S, train), "cell": w}


# ---------------------------------------------- 6. evaluation: what metrics miss
def metric_pitfalls(n: int = 5000, seed: int = 0) -> dict:
    """Three degenerate 'models': a single Gaussian with the data's mean and covariance (Frechet distance near 0, quality
    near 0); a copy of the training set (perfect quality, nearest-training distance 0); and fresh data for reference."""
    train = ring(n, seed)
    rng = np.random.default_rng(seed + 5)
    gauss = rng.multivariate_normal(train.mean(0), np.cov(train.T), n)
    return {"gaussian": sample_metrics(gauss, train), "copy": sample_metrics(train.copy(), train),
            "fresh": sample_metrics(ring(n, seed + 3), train)}


def figure_points(vae: dict, gan: dict, ddpm: dict) -> dict:
    """Coordinates of the four scatter panels: fresh data and the samples of the three trained models."""
    return {"data": np.round(ring(FIG_N, 42), 2).tolist(), "vae": vae["fig"], "gan": gan["fig"], "ddpm": ddpm["fig"]}
