"""Sequence models: RNN, LSTM, GRU and seq2seq (chapter: Sequence Models: RNN, LSTM and seq2seq).

Every experiment has a known answer: an AR(1) process with a known noise floor, a recall task whose Bayes
accuracy is 1 (chance 0.5), and sequence reversal, where the correct alignment between output and input
positions is known. Training runs on one CPU thread, so results are deterministic. Requires torch.
"""
import math
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------- listings
def rnn_forward(x, W, U, b, h0):
    """Elman RNN over a sequence. x: (T, d); W: (h, h); U: (h, d).

    Returns all hidden states, shape (T, h).
    """
    h, states = h0, []
    for x_t in x:                        # one step per time index
        h = torch.tanh(W @ h + U @ x_t + b)
        states.append(h)
    return torch.stack(states)


def lstm_cell(x_t, h, c, W, U, b):
    """One LSTM step. W: (4h, h), U: (4h, d), b: (4h,).

    Gate order (i, f, g, o) as in torch.nn.LSTM.
    """
    z = W @ h + U @ x_t + b
    i, f, g, o = z.chunk(4)
    i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
    c = f * c + i * torch.tanh(g)        # additive memory path
    h = o * torch.tanh(c)
    return h, c


def additive_attention(s, H, Wa, Ua, va):
    """Bahdanau attention. s: decoder state (h,); H: (L, h).

    Returns weights alpha (L,) and context vector (h,).
    """
    e = torch.tanh(H @ Ua.T + Wa @ s) @ va   # one score per position
    alpha = torch.softmax(e, dim=0)
    return alpha, alpha @ H


def teacher_forcing_loss(model, x, y, bos):
    """Cross-entropy of y given x; the decoder reads true y[t-1]."""
    start = torch.full_like(y[:, :1], bos)
    y_in = torch.cat([start, y[:, :-1]], dim=1)
    logits, _ = model(x, y_in)
    V = logits.shape[-1]
    return F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))


# ---------------------------------------------- small helpers
@contextmanager
def one_thread():
    """Run torch on a single thread (faster for tiny RNNs, and deterministic)."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# ---------------------------------------------- autoregressive baseline: AR(1)
def ar1(n: int, phi: float, sigma: float = 1.0, seed: int = 0) -> torch.Tensor:
    """x_t = phi x_{t-1} + eps_t, eps ~ N(0, sigma^2), started from the stationary law."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(n, generator=g, dtype=torch.float64) * sigma
    x = torch.empty(n, dtype=torch.float64)
    x[0] = eps[0] / math.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def ar1_experiment(n_train: int = 1000, n_test: int = 10000, phi: float = 0.8, seed: int = 0) -> dict:
    """Least-squares phi on a training series, and test MSE of the fitted, true and mean predictors."""
    xs = ar1(n_train, phi, seed=seed)
    phi_hat = float((xs[1:] @ xs[:-1]) / (xs[:-1] @ xs[:-1]))
    xt = ar1(n_test, phi, seed=seed + 1)
    prev, nxt = xt[:-1], xt[1:]
    return {"phi_hat": phi_hat, "mse_fit": float(((nxt - phi_hat * prev) ** 2).mean()),
            "mse_true": float(((nxt - phi * prev) ** 2).mean()), "mse_mean": float((nxt ** 2).mean()),
            "var": 1 / (1 - phi ** 2)}


# ---------------------------------------------- hand-sized examples
def scalar_rnn(xs, w: float, u: float, b: float = 0.0, h0: float = 0.0):
    """Hidden states and the BPTT factors dh_t/dh_{t-1} = w (1 - h_t^2) of a scalar tanh RNN."""
    h, hs, factors = h0, [], []
    for x in xs:
        h = math.tanh(w * h + u * x + b)
        hs.append(h)
        factors.append(w * (1 - h ** 2))
    return hs, factors


def lstm_scalar_step(z, c_prev: float):
    """Scalar LSTM step from gate pre-activations z = (z_i, z_f, z_g, z_o)."""
    i, f, o = sigmoid(z[0]), sigmoid(z[1]), sigmoid(z[3])
    g = math.tanh(z[2])
    c = f * c_prev + i * g
    return {"i": i, "f": f, "g": g, "o": o, "c": c, "h": o * math.tanh(c)}


def param_counts(d: int, h: int) -> dict:
    """Parameters of torch.nn.RNN, GRU and LSTM (one layer, two bias vectors per gate block)."""
    return {name: sum(p.numel() for p in cls(d, h).parameters())
            for name, cls in (("rnn", nn.RNN), ("gru", nn.GRU), ("lstm", nn.LSTM))}


# ---------------------------------------------- recall task: remember the first bit for T steps
def recall_batch(n: int, T: int, gen: torch.Generator):
    """n sequences of T random bits; the label is the first bit (Bayes accuracy 1, chance 0.5)."""
    x = torch.randint(0, 2, (n, T), generator=gen)
    return x, x[:, 0].clone()


class RecallNet(nn.Module):
    """Embedding -> one recurrent layer -> linear read-out of the last hidden state."""

    def __init__(self, kind: str, hidden: int = 16, gate_bias: float | None = None):
        super().__init__()
        self.emb = nn.Embedding(2, 4)
        self.rnn = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[kind](4, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 2)
        if gate_bias is not None:            # LSTM forget gate / GRU update gate: block 1 of the biases
            with torch.no_grad():
                for name, p in self.rnn.named_parameters():
                    if "bias" in name:
                        p.zero_()
                        p[hidden:2 * hidden] = gate_bias / 2     # bias_ih + bias_hh = gate_bias

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        return self.out(h[:, -1])


def train_recall(kind: str, T: int, gate_bias: float | None = None, steps: int = 1500, seed: int = 0,
                 hidden: int = 16):
    """Adam (lr 0.01), batch 64, gradient clipping at norm 1. Returns the model and its test accuracy."""
    with one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = RecallNet(kind, hidden, gate_bias)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(steps):
            x, y = recall_batch(64, T, g)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        x, y = recall_batch(2000, T, torch.Generator().manual_seed(10_000 + seed))
        with torch.no_grad():
            acc = (model(x).argmax(1) == y).float().mean().item()
    return model, acc


RECALL_CONFIGS = (("rnn", None), ("gru", None), ("gru", 3.0), ("lstm", 0.0), ("lstm", 1.0), ("lstm", 3.0),
                  ("lstm", 5.0))
RECALL_T = (10, 30, 100)


def recall_table(seeds=(0, 1)) -> dict:
    """Test accuracy for every configuration, sequence length and seed."""
    return {(kind, gb, T): [train_recall(kind, T, gb, seed=s)[1] for s in seeds]
            for kind, gb in RECALL_CONFIGS for T in RECALL_T}


def gradient_ratio(kind: str, T: int, gate_bias: float | None = None, hidden: int = 16) -> float:
    """At initialization: mean ||dh_T/dx_1|| / mean ||dh_T/dx_T|| over 256 Gaussian input sequences."""
    with one_thread():
        torch.manual_seed(0)
        rnn = RecallNet(kind, hidden, gate_bias).rnn
        x = torch.randn(256, T, 4, generator=torch.Generator().manual_seed(1)).requires_grad_()
        h, _ = rnn(x)
        h[:, -1].sum().backward()
        norms = x.grad.norm(dim=2).mean(0)
    return (norms[0] / norms[-1]).item()


def latch_analysis(T: int = 30, seed: int = 0) -> dict:
    """What the trained vanilla RNN stores: spectral radius of W before and after training, and the
    hidden unit that carries the label (its correlation with the label and how often it is saturated)."""
    with one_thread():
        torch.manual_seed(seed)
        radius_before = torch.linalg.eigvals(RecallNet("rnn").rnn.weight_hh_l0.detach()).abs().max().item()
    model, acc = train_recall("rnn", T, seed=seed)
    W = model.rnn.weight_hh_l0.detach()
    x, y = recall_batch(1000, T, torch.Generator().manual_seed(5))
    with torch.no_grad():
        h, _ = model.rnn(model.emb(x))
    corr = [abs(torch.corrcoef(torch.stack([h[:, -1, j], y.float()]))[0, 1]).item() for j in range(h.shape[2])]
    j = max(range(len(corr)), key=corr.__getitem__)
    return {"acc": acc, "radius_before": radius_before, "radius_after": torch.linalg.eigvals(W).abs().max().item(),
            "corr": corr[j], "saturated": (h[:, :, j].abs() > 0.95).float().mean().item()}


# ---------------------------------------------- seq2seq: reverse a string of digits
DIGITS, BOS = 10, 10


def reverse_batch(n: int, L: int, gen: torch.Generator):
    x = torch.randint(0, DIGITS, (n, L), generator=gen)
    return x, x.flip(1)


class Seq2Seq(nn.Module):
    """GRU encoder and GRU-cell decoder, optionally with additive (Bahdanau) attention."""

    def __init__(self, attention: bool, hidden: int = 64, emb: int = 32):
        super().__init__()
        self.attention = attention
        self.src = nn.Embedding(DIGITS, emb)
        self.tgt = nn.Embedding(DIGITS + 1, emb)
        self.enc = nn.GRU(emb, hidden, batch_first=True)
        self.dec = nn.GRUCell(emb + (hidden if attention else 0), hidden)
        if attention:
            self.Wa = nn.Linear(hidden, hidden, bias=False)
            self.Ua = nn.Linear(hidden, hidden, bias=False)
            self.va = nn.Linear(hidden, 1, bias=False)
        self.out = nn.Linear(hidden * (2 if attention else 1), DIGITS)

    def step(self, prev, s, H, UH):
        """One decoder step from the previous token; returns logits, new state and attention weights."""
        e = self.tgt(prev)
        if not self.attention:
            s = self.dec(e, s)
            return self.out(s), s, None
        a = torch.softmax(self.va(torch.tanh(self.Wa(s)[:, None] + UH)).squeeze(-1), dim=1)
        ctx = (a[:, :, None] * H).sum(1)
        s = self.dec(torch.cat([e, ctx], 1), s)
        return self.out(torch.cat([s, ctx], 1)), s, a

    def encode(self, x):
        H, s = self.enc(self.src(x))
        return H, s[0], (self.Ua(H) if self.attention else None)

    def forward(self, x, y_in):
        H, s, UH = self.encode(x)
        logits, alphas = [], []
        for t in range(y_in.shape[1]):
            lo, s, a = self.step(y_in[:, t], s, H, UH)
            logits.append(lo)
            alphas.append(a)
        return torch.stack(logits, 1), (torch.stack(alphas, 1) if self.attention else None)

    @torch.no_grad()
    def greedy(self, x):
        H, s, UH = self.encode(x)
        prev = torch.full((x.shape[0],), BOS)
        out, alphas = [], []
        for _ in range(x.shape[1]):
            lo, s, a = self.step(prev, s, H, UH)
            prev = lo.argmax(1)
            out.append(prev)
            alphas.append(a)
        return torch.stack(out, 1), (torch.stack(alphas, 1) if self.attention else None)


def train_reverse(attention: bool, steps: int = 3000, seed: int = 0, lengths=(3, 20)) -> Seq2Seq:
    """Teacher forcing, Adam (lr 0.003), batch 64, clipping at 1; length drawn uniformly from `lengths`."""
    with one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = Seq2Seq(attention)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(steps):
            L = int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=g))
            x, y = reverse_batch(64, L, g)
            loss = teacher_forcing_loss(model, x, y, BOS)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def evaluate_reverse(model: Seq2Seq, L: int, n: int = 500) -> dict:
    """Greedy decoding: token accuracy, whole-sequence accuracy and, with attention, the mean weight
    that output step i (i >= 1) puts on input position L - i, one step after the mirrored position."""
    with one_thread():
        x, y = reverse_batch(n, L, torch.Generator().manual_seed(123 + L))
        pred, a = model.greedy(x)
    out = {"token": (pred == y).float().mean().item(), "sequence": (pred == y).all(1).float().mean().item()}
    if a is not None:
        i = torch.arange(1, L)
        out["after"] = a[:, i, L - i].mean().item()
        j = torch.arange(L)
        out["mirror"] = a[:, j, L - 1 - j].mean().item()
    return out


REVERSE_L = (5, 10, 15, 20, 30)


def reverse_table(seeds=(0, 1)) -> dict:
    """Mean over seeds of every evaluation quantity, for both models and every test length."""
    out = {}
    for attention in (False, True):
        models = [train_reverse(attention, seed=s) for s in seeds]
        for L in REVERSE_L:
            evals = [evaluate_reverse(m, L) for m in models]
            out[(attention, L)] = {k: sum(e[k] for e in evals) / len(evals) for k in evals[0]}
    return out


# ---------------------------------------------- cost of recurrence
def flops_per_layer(n: int, d: int) -> dict:
    """Leading-order multiply-adds: recurrent layer n d^2, self-attention scores and mixing 2 n^2 d."""
    return {"recurrent": n * d * d, "attention": 2 * n * n * d}


def sequential_timing(n: int, d: int = 128, repeats: int = 3) -> dict:
    """Wall-clock seconds for one GRU layer versus one self-attention layer on a length-n sequence
    (machine dependent; only the ratio's growth with n is asserted by the tests)."""
    with one_thread(), torch.no_grad():
        torch.manual_seed(0)
        x = torch.randn(1, n, d)
        gru = nn.GRU(d, d, batch_first=True)
        Wq, Wk, Wv = (torch.randn(d, d) / math.sqrt(d) for _ in range(3))

        def attention():
            q, k, v = x @ Wq, x @ Wk, x @ Wv
            return torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), -1) @ v

        out = {}
        for name, fn in (("gru", lambda: gru(x)), ("attention", attention)):
            fn()
            t = time.perf_counter()
            for _ in range(repeats):
                fn()
            out[name] = (time.perf_counter() - t) / repeats
    return out
