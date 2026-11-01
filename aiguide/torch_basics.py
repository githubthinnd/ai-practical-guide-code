"""Deep learning programming with PyTorch (chapter: Deep learning programming with PyTorch).

Every example connects PyTorch to something already computed by hand: the two-layer network of the
neural-networks chapter (aiguide/neural_nets.py) is rebuilt with autograd and nn.Module, and must give
the same gradients and the same training curve. Requires torch (extra `dl` in code/pyproject.toml).
"""
import io
import math

import torch
from torch import nn

from aiguide import neural_nets


# ---------------------------------------------------------------- tensors, dtypes and memory
def dtype_table():
    """Machine epsilon, largest value and bytes per element of three floating-point types."""
    rows = {}
    for name, dt in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        f = torch.finfo(dt)
        rows[name] = (f.eps, f.max, f.bits // 8)
    return rows


def tensor_megabytes(shape, dtype) -> float:
    return math.prod(shape) * torch.finfo(dtype).bits / 8 / 2 ** 20


def add_small(dtype) -> float:
    """1 + 2^-8 computed in the given dtype."""
    return float(torch.tensor(1.0, dtype=dtype) + torch.tensor(2.0 ** -8, dtype=dtype))


# ---------------------------------------------------------------- autograd on the hand example
def hand_example_grads():
    """The two-layer network of the neural-networks chapter, differentiated by autograd."""
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    W1 = torch.tensor([[0.1, 0.2], [-0.3, 0.4]], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor([0.0, 0.1], dtype=torch.float64, requires_grad=True)
    w2 = torch.tensor([0.7, -0.5], dtype=torch.float64, requires_grad=True)
    b2 = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    h = torch.relu(W1 @ x + b1)            # autograd records each operation as it runs
    z2 = w2 @ h + b2
    loss = nn.functional.binary_cross_entropy_with_logits(z2, torch.tensor(1.0, dtype=torch.float64))
    loss.backward()                         # fills .grad of every leaf with requires_grad=True
    return loss.item(), W1.grad, w2.grad, z2.grad_fn.name()


def accumulation_demo() -> tuple[float, float]:
    """Calling backward twice without zeroing doubles .grad: gradients accumulate."""
    w = torch.tensor(3.0, requires_grad=True)
    (w * w).backward()
    once = w.grad.item()
    (w * w).backward()
    return once, w.grad.item()


# ---------------------------------------------------------------- modules and initialization
def mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])      # no activation after the last layer


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def default_init_std(fan_in: int, fan_out: int, seed: int = 0) -> float:
    """Empirical std of the default weights of nn.Linear(fan_in, fan_out)."""
    torch.manual_seed(seed)
    return nn.Linear(fan_in, fan_out).weight.std().item()


# ---------------------------------------------------------------- data loading
def batch_sizes(n: int, batch: int, drop_last: bool, seed: int = 0) -> list[int]:
    ds = torch.utils.data.TensorDataset(torch.arange(n, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=drop_last, generator=g)
    return [len(xb) for (xb,) in loader]


def first_batch(n: int, batch: int, seed: int) -> list[int]:
    ds = torch.utils.data.TensorDataset(torch.arange(n))
    g = torch.Generator().manual_seed(seed)
    (xb,) = next(iter(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, generator=g)))
    return xb.tolist()


# ---------------------------------------------------------------- the standard training loop
class TwoLayer(nn.Module):
    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.hidden = nn.Linear(d_in, d_hidden)
        self.out = nn.Linear(d_hidden, 1)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x))).squeeze(-1)   # logits


def from_numpy_mlp(np_net) -> TwoLayer:
    """Copy the weights of neural_nets.MLP so that both implementations start identically."""
    model = TwoLayer(np_net.W1.shape[0], np_net.W1.shape[1]).double()
    with torch.no_grad():
        model.hidden.weight.copy_(torch.from_numpy(np_net.W1.T))
        model.hidden.bias.copy_(torch.from_numpy(np_net.b1))
        model.out.weight.copy_(torch.from_numpy(np_net.w2[None, :]))
        model.out.bias.fill_(np_net.b2)
    return model


def train(model, X, y, lr: float, steps: int, zero_grad: bool = True, log_every: int = 500):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    for t in range(steps):
        if zero_grad:
            opt.zero_grad()                 # 1. clear the gradients of the previous step
        loss = loss_fn(model(X), y)         # 2-3. forward pass and loss
        loss.backward()                     # 4. backward pass
        opt.step()                          # 5. update the parameters
        if t % log_every == 0:
            history.append((t, loss.item()))
    with torch.no_grad():
        history.append((steps, loss_fn(model(X), y).item()))
    return history


def circles_torch_vs_numpy(steps: int = 2000, lr: float = 0.5):
    """Train the same network from the same initial weights with NumPy and with PyTorch."""
    X, y = neural_nets.circles()
    np_net = neural_nets.MLP(2, 16, seed=0)
    model = from_numpy_mlp(np_net)
    torch_hist = train(model, torch.from_numpy(X), torch.from_numpy(y), lr, steps)
    _, np_hist = neural_nets.train_mlp(X, y, d_hidden=16, lr=lr, steps=steps, seed=0)
    return torch_hist, np_hist


# ---------------------------------------------------------------- train/eval, checkpoints, early stopping
def dropout_demo(p: float = 0.5, n: int = 10000, seed: int = 0):
    torch.manual_seed(seed)
    drop = nn.Dropout(p)
    x = torch.ones(n)
    drop.train()
    y_train = drop(x)
    drop.eval()
    y_eval = drop(x)
    return (y_train == 0).float().mean().item(), sorted(set(y_train.tolist())), y_train.mean().item(), \
        bool(torch.equal(y_eval, x))


def checkpoint_roundtrip(seed: int = 0) -> float:
    """Save a model's state_dict to bytes, load it into a fresh model, compare outputs."""
    torch.manual_seed(seed)
    a = mlp([4, 8, 2])
    buf = io.BytesIO()
    torch.save(a.state_dict(), buf)
    buf.seek(0)
    torch.manual_seed(seed + 1)
    b = mlp([4, 8, 2])
    b.load_state_dict(torch.load(buf))
    x = torch.randn(5, 4)
    return (a(x) - b(x)).abs().max().item()


def early_stopping(val_losses: list[float], patience: int) -> tuple[int, int]:
    """Stop after `patience` epochs without improvement. Returns (stop epoch, best epoch), 1-based."""
    best, best_epoch, waited = math.inf, 0, 0
    for epoch, v in enumerate(val_losses, start=1):
        if v < best:
            best, best_epoch, waited = v, epoch, 0
        else:
            waited += 1
            if waited == patience:
                return epoch, best_epoch
    return len(val_losses), best_epoch


VAL_LOSSES = [0.69, 0.52, 0.41, 0.37, 0.36, 0.38, 0.37, 0.39, 0.40, 0.42]


# ---------------------------------------------------------------- debugging
def overfit_one_batch(steps: int = 300, seed: int = 0) -> tuple[float, float]:
    """A healthy model must drive the loss on one small batch (here: random labels) towards 0."""
    torch.manual_seed(seed)
    X = torch.randn(32, 10)
    y = torch.randint(0, 2, (32,)).float()
    model = TwoLayer(10, 64)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    first = loss_fn(model(X), y).item()
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
    return first, loss_fn(model(X), y).item()


def zero_grad_bug(steps: int = 200, lr: float = 0.05):
    """The same training with and without opt.zero_grad(): final losses."""
    X, y = neural_nets.circles()
    out = {}
    for zero in (True, False):
        model = from_numpy_mlp(neural_nets.MLP(2, 16, seed=0))
        out[zero] = train(model, torch.from_numpy(X), torch.from_numpy(y), lr, steps, zero_grad=zero)[-1][1]
    return out[True], out[False]


def gradcheck_two_layer(seed: int = 0) -> bool:
    torch.manual_seed(seed)
    model = TwoLayer(3, 4).double()
    x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    return torch.autograd.gradcheck(lambda inp: model(inp), (x,))


# ---------------------------------------------------------------- reproducibility
def run_once(seed: int, steps: int = 50) -> float:
    torch.manual_seed(seed)
    X = torch.randn(64, 2)
    y = (X[:, 0] * X[:, 1] > 0).float()
    model = TwoLayer(2, 8)
    return train(model, X, y, lr=0.1, steps=steps, log_every=steps)[-1][1]


def quadratic_zero_grad(steps: int = 100, lr: float = 0.1):
    """Minimize f(w) = w^2 / 2 from w = 1 with SGD, with and without zeroing .grad.

    Without zeroing, .grad holds the sum of all past gradients, so the update becomes
    w <- w - lr * (g_1 + ... + g_t): momentum with no damping, which oscillates instead of converging.
    Returns the trajectories of w for both cases.
    """
    paths = {}
    for zero in (True, False):
        w = torch.tensor(1.0, requires_grad=True)
        opt = torch.optim.SGD([w], lr=lr)
        path = [w.item()]
        for _ in range(steps):
            if zero:
                opt.zero_grad()
            (0.5 * w * w).backward()
            opt.step()
            path.append(w.item())
        paths[zero] = path
    return paths[True], paths[False]
