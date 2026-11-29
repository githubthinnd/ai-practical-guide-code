"""Training deep networks effectively (chapter: Training deep networks effectively).

Each technique is measured against a prediction made before the experiment: a variance formula for
initialization, a convergence rate for the optimizers, the Bayes accuracy for regularization. Runs on CPU
in seconds. Requires torch (extra `dl` in code/pyproject.toml).
"""
import math
import statistics

import torch
from torch import nn

from aiguide import neural_nets
from aiguide import torch_basics as tb


# ---------------------------------------------------------------- initialization
def init_weight(kind: str, width: int, gen: torch.Generator) -> torch.Tensor:
    """A width x width weight matrix drawn by one of four schemes."""
    if kind == "small":                                  # N(0, 0.01^2)
        return torch.randn(width, width, generator=gen) * 0.01
    if kind == "default":                                # nn.Linear: U(-1/sqrt(n), 1/sqrt(n))
        return (torch.rand(width, width, generator=gen) * 2 - 1) / math.sqrt(width)
    if kind == "xavier":                                 # Var = 2 / (n_in + n_out)
        return torch.randn(width, width, generator=gen) * math.sqrt(2 / (width + width))
    if kind == "he":                                     # Var = 2 / n_in
        return torch.randn(width, width, generator=gen) * math.sqrt(2 / width)
    raise ValueError(kind)


def activation_rms(kind: str, depth: int = 50, width: int = 256, n: int = 1000, seed: int = 0,
                   layers=(1, 10, 50)) -> dict[int, float]:
    """RMS of the activations after l ReLU layers, input x ~ N(0, I)."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(n, width, generator=gen)
    out = {}
    for layer in range(1, depth + 1):
        a = torch.relu(a @ init_weight(kind, width, gen).T)
        if layer in layers:
            out[layer] = a.pow(2).mean().sqrt().item()
    return out


VARIANCE = {"small": lambda n: 1e-4, "default": lambda n: 1 / (3 * n),
            "xavier": lambda n: 1 / n, "he": lambda n: 2 / n}


def theory_rms(kind: str, layer: int, width: int = 256) -> float:
    """Each ReLU layer multiplies E[a^2] by n * Var(w) / 2."""
    return (width * VARIANCE[kind](width) / 2) ** (layer / 2)


# ---------------------------------------------------------------- vanishing and exploding gradients
def gradient_ratio(act: str, gain: float, depth: int = 20, width: int = 64, seed: int = 0) -> float:
    """||dL/dh_1|| / ||dL/dh_depth|| at initialization on the two-circles data."""
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    f = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu}[act]
    torch.manual_seed(seed)
    h, hs, d = X, [], 2
    for _ in range(depth):
        W = (torch.randn(width, d) * gain / math.sqrt(d)).requires_grad_()
        h = f(h @ W.T)
        h.retain_grad()                                  # keep dL/dh for this layer
        hs.append(h)
        d = width
    w_out = torch.randn(d) / math.sqrt(d)
    nn.functional.binary_cross_entropy_with_logits(h @ w_out, y).backward()
    return (hs[0].grad.norm() / hs[-1].grad.norm()).item()


def clip_example() -> tuple[float, list[float]]:
    g = torch.zeros(2, requires_grad=True)
    g.grad = torch.tensor([3.0, 4.0])
    total = nn.utils.clip_grad_norm_([g], max_norm=1.0)
    return total.item(), g.grad.tolist()


# ---------------------------------------------------------------- normalization
X_NORM = torch.tensor([[1.0, 2.0, 3.0, 6.0], [3.0, 2.0, 5.0, 2.0]])


def norms_demo():
    """BatchNorm (per column), LayerNorm and RMSNorm (per row) on the same 2 x 4 batch."""
    bn = nn.BatchNorm1d(4)
    bn.train()
    out_bn = bn(X_NORM).detach()
    out_ln = nn.LayerNorm(4)(X_NORM).detach()
    out_rms = nn.RMSNorm(4, eps=1e-6)(X_NORM).detach()
    return out_bn, out_ln, out_rms, bn.running_mean.tolist(), bn.running_var.tolist()


def batchnorm_single_example() -> str:
    """BatchNorm in training mode cannot normalize a batch of one example."""
    try:
        nn.BatchNorm1d(4).train()(X_NORM[:1])
    except ValueError as e:
        return str(e)
    return ""


# ---------------------------------------------------------------- residual connections
class DeepMLP(nn.Module):
    def __init__(self, depth: int, width: int, residual: bool):
        super().__init__()
        self.inp = nn.Linear(2, width)
        self.blocks = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.out = nn.Linear(width, 1)
        self.residual = residual
        self.scale = 1 / math.sqrt(depth)                   # keeps the sum of branches bounded
        for b in self.blocks:
            nn.init.kaiming_normal_(b.weight, nonlinearity="relu")
            nn.init.zeros_(b.bias)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            if self.residual:
                h = h + self.scale * torch.relu(b(h))      # identity path + learned change
            else:
                h = torch.relu(b(h))
        return self.out(h).squeeze(-1)


def train_deep(depth: int, residual: bool, optimizer: str = "sgd", steps: int = 300, seed: int = 0) -> float:
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    torch.manual_seed(seed)
    model = DeepMLP(depth, 32, residual)
    if optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(model(X), y).backward()
        opt.step()
    with torch.no_grad():
        return loss_fn(model(X), y).item()


# ---------------------------------------------------------------- optimizers
def quadratic_steps(make_opt, kappa: float = 100.0, tol: float = 1e-6, steps: int = 1000):
    """Minimize f = (x^2 + kappa y^2) / 2 from (1, 1); first step with f < tol."""
    w = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
    h = torch.tensor([1.0, kappa], dtype=torch.float64)
    opt = make_opt([w])
    for t in range(1, steps + 1):
        opt.zero_grad()
        (0.5 * (h * w * w).sum()).backward()
        opt.step()
        if 0.5 * (h * w.detach() ** 2).sum().item() < tol:
            return t
    return None


OPTIMIZERS = {
    "sgd": lambda p: torch.optim.SGD(p, lr=0.019),
    "momentum": lambda p: torch.optim.SGD(p, lr=0.019, momentum=0.9),
    "heavy-ball": lambda p: torch.optim.SGD(p, lr=4 / (1 + 10) ** 2, momentum=(9 / 11) ** 2),
    "adam": lambda p: torch.optim.Adam(p, lr=0.1),
}


def momentum_on_half_square(beta: float, lr: float = 0.1, steps: int = 100) -> list[float]:
    """f(w) = w^2 / 2 with PyTorch's momentum: v <- beta v + g, w <- w - lr v."""
    w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([w], lr=lr, momentum=beta)
    path = [w.item()]
    for _ in range(steps):
        opt.zero_grad()
        (0.5 * w * w).backward()
        opt.step()
        path.append(w.item())
    return path


def adam_first_step(grad=(0.1, 100.0), lr: float = 1e-3) -> list[float]:
    w = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    w.grad = torch.tensor(grad)
    opt.step()
    return w.tolist()


def decay_only(opt_cls, weight_decay: float, steps: int = 100, lr: float = 1e-3) -> list[float]:
    """Weights (1, 10) with zero loss gradient: only the weight decay moves them."""
    w = torch.tensor([1.0, 10.0], dtype=torch.float64, requires_grad=True)
    opt = opt_cls([w], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        (0 * w).sum().backward()
        opt.step()
    return w.tolist()


def warmup_cosine(t: int, lr_max: float, warmup: int, total: int, lr_min: float = 0.0) -> float:
    """Linear warmup to lr_max over `warmup` steps, then cosine decay to lr_min at step `total`."""
    if t < warmup:
        return lr_max * t / warmup
    progress = (t - warmup) / (total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


def torch_cosine(lr_max: float, steps: int) -> list[float]:
    """The same cosine part from torch.optim.lr_scheduler.CosineAnnealingLR."""
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=lr_max)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lrs = []
    for _ in range(steps + 1):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


# ---------------------------------------------------------------- regularization
def noisy_circles(n: int, seed: int, noise: float = 0.25):
    """Rings of radius 0.4 and 1.0 with N(0, noise^2) radial noise; the angle carries no information."""
    gen = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=gen).float()
    r = torch.where(y == 1, 1.0, 0.4) + noise * torch.randn(n, generator=gen)
    a = 2 * math.pi * torch.rand(n, generator=gen)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1), y


def bayes_accuracy(noise: float = 0.25) -> float:
    """Best possible accuracy: classify by r < 0.7, the midpoint of the two radii."""
    return 0.5 * (1 + math.erf(0.3 / noise / math.sqrt(2)))


def bayes_rule_test_accuracy() -> float:
    """Accuracy of the Bayes rule r < 0.7 on the same test set the networks are scored on."""
    X, y = noisy_circles(2000, 1)
    return ((X.norm(dim=1) > 0.7).float() == y).float().mean().item()


def rotate(X, gen):
    a = 2 * math.pi * torch.rand(len(X), generator=gen)
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1]], 1)


def regularized_run(dropout: float = 0.0, weight_decay: float = 0.0, augment: bool = False,
                    seed: int = 0, steps: int = 1000) -> tuple[float, float]:
    """40 training points drawn with `seed`, a 2-128-128-1 network, AdamW. Returns (test loss, test accuracy)."""
    Xtr, ytr = noisy_circles(40, 100 + seed)
    Xte, yte = noisy_circles(2000, 1)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(steps):
        X = rotate(Xtr, gen) if augment else Xtr        # rotation does not change the label
        opt.zero_grad()
        loss_fn(model(X).squeeze(-1), ytr).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model(Xte).squeeze(-1)
        return loss_fn(z, yte).item(), ((z > 0).float() == yte).float().mean().item()


REG_CONFIGS = {"none": {}, "wd": {"weight_decay": 1.0}, "dropout": {"dropout": 0.3}, "augment": {"augment": True}}


def regularization_table(seeds=range(10)) -> dict[str, tuple[float, float, float]]:
    """Mean test loss, mean test accuracy and its standard deviation over seeds, per configuration."""
    out = {}
    for name, kw in REG_CONFIGS.items():
        runs = [regularized_run(seed=s, **kw) for s in seeds]
        acc = [r[1] for r in runs]
        out[name] = (statistics.mean(r[0] for r in runs), statistics.mean(acc), statistics.stdev(acc))
    return out


# ---------------------------------------------------------------- mixed precision
def fp16_limits():
    h, b = torch.float16, torch.bfloat16
    return {"fp16_1e-8": torch.tensor(1e-8, dtype=h).item(),
            "fp16_scaled": torch.tensor(1e-8 * 1024, dtype=h).item(),
            "bf16_1e-8": torch.tensor(1e-8, dtype=b).item(),
            "fp16_smallest": 2.0 ** -24}


def accumulate_updates(dtype, n: int = 1000, step: float = 1e-4) -> float:
    w = torch.tensor(1.0, dtype=dtype)
    for _ in range(n):
        w = w + torch.tensor(step, dtype=dtype)
    return w.item()


def amp_train(steps: int = 200, lr: float = 0.5, seed: int = 0) -> float:
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    torch.manual_seed(seed)
    model = tb.TwoLayer(2, 16)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cpu")
    bce = nn.functional.binary_cross_entropy_with_logits
    for _ in range(steps):
        opt.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):     # forward pass in float16
            loss = bce(model(X), y)
        scaler.scale(loss).backward()                        # multiply the loss before backward
        scaler.step(opt)                                     # unscale; skip the step on inf/NaN
        scaler.update()                                      # adjust the scale factor
    return loss.item()


# ---------------------------------------------------------------- diagnosis
def lr_sweep(lrs=(1e-3, 1e-2, 1e-1, 0.5, 1.0, 3.0, 10.0), steps: int = 200) -> dict[float, float]:
    """Final loss of the two-layer network on the circles after `steps` SGD steps, per learning rate."""
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    out = {}
    for lr in lrs:
        torch.manual_seed(0)
        out[lr] = tb.train(tb.TwoLayer(2, 16), X, y, lr, steps, log_every=steps)[-1][1]
    return out


def dead_relu_fraction(lr: float, steps: int = 200) -> float:
    """Share of hidden ReLU units that output 0 on every training point after training."""
    X, y = (torch.tensor(v, dtype=torch.float32) for v in neural_nets.circles())
    torch.manual_seed(0)
    model = tb.TwoLayer(2, 16)
    tb.train(model, X, y, lr, steps, log_every=steps)
    with torch.no_grad():
        return (torch.relu(model.hidden(X)).sum(0) == 0).float().mean().item()
