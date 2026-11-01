"""Neural networks from first principles (chapter: Neural networks from first principles).

The first part is pure standard library, so every hand example of the chapter can be checked line by
line: the perceptron rule, a two-layer network that computes XOR, activation functions, a ReLU network
that interpolates x^2, and one full forward and backward pass. The second part is a small multilayer
perceptron written with NumPy, trained by the same backward pass in matrix form.
"""
import math

# ---------------------------------------------------------------- the perceptron
def perceptron_train(data, lr: float = 1.0, epochs: int = 10):
    """Rosenblatt's rule: on a mistake, add lr * (y - y_hat) * x to w (and to b).

    Returns the final (w, b) and the list of updates (epoch, x, y, w after, b after).
    """
    w, b = [0.0] * len(data[0][0]), 0.0
    updates = []
    for epoch in range(1, epochs + 1):
        mistakes = 0
        for x, y in data:
            y_hat = 1 if sum(wi * xi for wi, xi in zip(w, x)) + b > 0 else 0
            if y_hat != y:
                w = [wi + lr * (y - y_hat) * xi for wi, xi in zip(w, x)]
                b += lr * (y - y_hat)
                mistakes += 1
                updates.append((epoch, x, y, list(w), b))
        if mistakes == 0:
            break
    return w, b, updates


AND = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]
XOR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def relu(z: float) -> float:
    return z if z > 0 else 0.0


def xor_net(x1: float, x2: float) -> float:
    """Two hidden ReLU units: h1 = relu(x1 - x2), h2 = relu(x2 - x1); output h1 + h2 = |x1 - x2|."""
    return relu(x1 - x2) + relu(x2 - x1)


# ---------------------------------------------------------------- activation functions
def sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def gelu(z: float) -> float:
    """GELU(z) = z * Phi(z), with Phi the standard normal CDF."""
    return z * 0.5 * (1 + math.erf(z / math.sqrt(2)))


ACTIVATIONS = {
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (math.tanh, lambda z: 1 - math.tanh(z) ** 2),
    "relu": (relu, lambda z: 1.0 if z > 0 else 0.0),
    "gelu": (gelu, lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
             + z * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)),
}


# ---------------------------------------------------------------- universal approximation, constructively
def relu_interpolant(f, k: int):
    """A one-hidden-layer ReLU network with k + 1 units that linearly interpolates f on [0, 1]
    at the knots 0, 1/k, ..., 1. Returns the network as a function of x."""
    knots = [i / k for i in range(k + 1)]
    slopes = [(f(knots[i + 1]) - f(knots[i])) * k for i in range(k)]
    # Output weight of unit i is the change of slope at knot i (unit i computes relu(x - knot_i)).
    a = [slopes[0]] + [slopes[i] - slopes[i - 1] for i in range(1, k)]
    c = f(0.0)
    return lambda x: c + sum(ai * relu(x - t) for ai, t in zip(a, knots[:-1]))


def max_error(f, g, grid: int = 20001) -> float:
    return max(abs(f(i / (grid - 1)) - g(i / (grid - 1))) for i in range(grid))


# ---------------------------------------------------------------- one forward and backward pass by hand
def two_layer_pass(x, W1, b1, w2, b2, y):
    """Hidden ReLU layer, one sigmoid output, binary cross-entropy. Returns every intermediate."""
    z1 = [sum(wij * xj for wij, xj in zip(row, x)) + bi for row, bi in zip(W1, b1)]
    h = [relu(z) for z in z1]
    z2 = sum(wi * hi for wi, hi in zip(w2, h)) + b2
    p = sigmoid(z2)
    loss = -(y * math.log(p) + (1 - y) * math.log(1 - p))
    d2 = p - y                                             # dL/dz2 for sigmoid + cross-entropy
    g_w2 = [d2 * hi for hi in h]
    g_b2 = d2
    d_h = [d2 * wi for wi in w2]
    d1 = [dh * (1.0 if z > 0 else 0.0) for dh, z in zip(d_h, z1)]
    g_W1 = [[di * xj for xj in x] for di in d1]
    g_b1 = d1
    return {"z1": z1, "h": h, "z2": z2, "p": p, "loss": loss, "d2": d2, "g_w2": g_w2,
            "g_b2": g_b2, "d_h": d_h, "d1": d1, "g_W1": g_W1, "g_b1": g_b1}


def mlp_flops(sizes: list[int]) -> tuple[int, int]:
    """Multiply-add FLOPs (2 per weight) of one forward pass and of one backward pass per example.

    The backward pass needs two matrix products per layer (gradient for the weights and for the
    layer input), except that the input layer needs no gradient for its input."""
    forward = sum(2 * a * b for a, b in zip(sizes, sizes[1:]))
    backward = forward + sum(2 * a * b for a, b in zip(sizes[1:], sizes[2:]))
    return forward, backward


def param_count(sizes: list[int]) -> int:
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))


# ---------------------------------------------------------------- loss gradients at a confident mistake
def logit_gradients(z: float, y: float) -> tuple[float, float]:
    """dL/dz for a sigmoid output with cross-entropy and with squared error."""
    p = sigmoid(z)
    return p - y, 2 * (p - y) * p * (1 - p)


# ---------------------------------------------------------------- the same network in NumPy
def circles(n: int = 400, seed: int = 0):
    """Two concentric rings with noise: no straight line separates the classes."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    r = np.where(y == 1, 1.0, 0.4) + rng.normal(0, 0.1, n)
    a = rng.uniform(0, 2 * np.pi, n)
    X = np.c_[r * np.cos(a), r * np.sin(a)]
    return X, y.astype(float)


class MLP:
    """One hidden ReLU layer, sigmoid output, binary cross-entropy, full-batch gradient descent."""

    def __init__(self, d_in: int, d_hidden: int, seed: int = 0):
        import numpy as np
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden))   # He initialization
        self.b1 = np.zeros(d_hidden)
        self.w2 = rng.normal(0, np.sqrt(1 / d_hidden), d_hidden)
        self.b2 = 0.0

    def forward(self, X):
        import numpy as np
        self.X = X
        self.Z1 = X @ self.W1 + self.b1                 # (n, h)
        self.H = np.maximum(self.Z1, 0)
        z2 = self.H @ self.w2 + self.b2                 # (n,)
        self.p = 1 / (1 + np.exp(-z2))
        return self.p

    def loss(self, y) -> float:
        import numpy as np
        p = np.clip(self.p, 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def backward(self, y):
        n = len(y)
        d2 = (self.p - y) / n                           # dL/dz2, averaged over the batch
        self.g_w2 = self.H.T @ d2
        self.g_b2 = d2.sum()
        D1 = d2[:, None] * self.w2[None, :] * (self.Z1 > 0)
        self.g_W1 = self.X.T @ D1
        self.g_b1 = D1.sum(axis=0)

    def step(self, lr: float):
        self.W1 -= lr * self.g_W1
        self.b1 -= lr * self.g_b1
        self.w2 -= lr * self.g_w2
        self.b2 -= lr * self.g_b2


def train_mlp(X, y, d_hidden: int = 16, lr: float = 0.5, steps: int = 2000, seed: int = 0):
    net = MLP(X.shape[1], d_hidden, seed)
    history = []
    for t in range(steps):
        net.forward(X)
        if t % 500 == 0:
            history.append((t, net.loss(y)))
        net.backward(y)
        net.step(lr)
    net.forward(X)
    history.append((steps, net.loss(y)))
    return net, history


def accuracy(p, y) -> float:
    return float(((p > 0.5) == (y == 1)).mean())


def gradient_check(net: MLP, X, y, eps: float = 1e-6) -> float:
    """Largest relative difference between backprop and central finite differences over W1."""
    import numpy as np
    net.forward(X)
    net.backward(y)
    analytic = net.g_W1.copy()
    worst = 0.0
    for idx in np.ndindex(net.W1.shape):
        old = net.W1[idx]
        net.W1[idx] = old + eps
        net.forward(X)
        up = net.loss(y)
        net.W1[idx] = old - eps
        net.forward(X)
        down = net.loss(y)
        net.W1[idx] = old
        numeric = (up - down) / (2 * eps)
        denom = max(abs(numeric), abs(analytic[idx]), 1e-12)
        worst = max(worst, abs(numeric - analytic[idx]) / denom)
    return worst


def train_logistic(X, y, lr: float = 0.5, steps: int = 2000):
    """The linear baseline: logistic regression by full-batch gradient descent (no hidden layer)."""
    import numpy as np
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * X.T @ (p - y) / len(y)
        b -= lr * float((p - y).mean())
    return 1 / (1 + np.exp(-(X @ w + b)))


def gd_step_two_layer(x, W1, b1, w2, b2, y, lr: float):
    """Apply one gradient step to the hand example and return the new loss."""
    r = two_layer_pass(x, W1, b1, w2, b2, y)
    W1n = [[w - lr * g for w, g in zip(row, grow)] for row, grow in zip(W1, r["g_W1"])]
    b1n = [b - lr * g for b, g in zip(b1, r["g_b1"])]
    w2n = [w - lr * g for w, g in zip(w2, r["g_w2"])]
    b2n = b2 - lr * r["g_b2"]
    return two_layer_pass(x, W1n, b1n, w2n, b2n, y)["loss"]
