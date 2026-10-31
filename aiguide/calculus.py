"""Calculus, automatic differentiation and optimization (chapter: Calculus, Automatic
Differentiation and Optimization).

Pure standard library. The examples are chosen so that the exact answer is known (a closed-form
derivative, the eigenvalues of a quadratic, the minimizer of a convex function); the numerical
methods are then checked against it.
"""
import math
import random


# ---------------------------------------------------------------- reverse-mode autodiff
class Value:
    """A scalar that records how it was computed, so that backward() can apply the chain rule."""

    def __init__(self, data: float, parents: tuple = (), local_grads: tuple = ()):
        self.data = data
        self.grad = 0.0
        self.parents = parents            # the Values this one was computed from
        self.local_grads = local_grads    # d(self)/d(parent) for each parent

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __sub__(self, other):
        return self + (-1.0) * (other if isinstance(other, Value) else Value(other))

    __radd__ = __add__
    __rmul__ = __mul__

    def __pow__(self, k: float):
        return Value(self.data ** k, (self,), (k * self.data ** (k - 1),))

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, (self,), (s * (1 - s),))

    def backward(self):
        """Visit nodes in reverse topological order and accumulate gradients (backpropagation)."""
        order, seen = [], set()

        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for p in v.parents:
                    visit(p)
                order.append(v)

        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, g in zip(v.parents, v.local_grads):
                p.grad += g * v.grad


# ---------------------------------------------------------------- forward-mode autodiff
class Dual:
    """A number a + b*eps with eps^2 = 0: the eps part carries the derivative forward."""

    def __init__(self, val: float, dot: float = 0.0):
        self.val, self.dot = val, dot

    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val + o.val, self.dot + o.dot)

    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val * o.val, self.dot * o.val + self.val * o.dot)

    def __sub__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val - o.val, self.dot - o.dot)

    __radd__ = __add__
    __rmul__ = __mul__

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.val))
        return Dual(s, self.dot * s * (1 - s))


def neuron_loss(w, b, x: float, y: float):
    """Squared error of one sigmoid neuron; works with floats, Value or Dual."""
    p = (w * x + b).sigmoid()
    return (p - y) * (p - y)


# ---------------------------------------------------------------- finite differences
def finite_difference_errors(f, df, x: float, hs: list[float]) -> list[tuple[float, float, float]]:
    """For each step h: (h, forward-difference error, central-difference error)."""
    out = []
    for h in hs:
        fwd = (f(x + h) - f(x)) / h
        cen = (f(x + h) - f(x - h)) / (2 * h)
        out.append((h, abs(fwd - df(x)), abs(cen - df(x))))
    return out


# ---------------------------------------------------------------- gradient descent
def gd_quadratic(lams: tuple[float, ...], eta: float, x0: tuple[float, ...], steps: int) -> list[float]:
    """Gradient descent on f(x) = 1/2 sum lam_i x_i^2. Returns the norm of x after each step
    (index 0 is the start); each coordinate is multiplied by (1 - eta * lam_i) per step."""
    x = list(x0)
    norms = [math.hypot(*x)]
    for _ in range(steps):
        x = [xi - eta * lam * xi for xi, lam in zip(x, lams)]
        norms.append(math.hypot(*x))
    return norms


def gd_1d(df, x0: float, eta: float, steps: int) -> float:
    x = x0
    for _ in range(steps):
        x -= eta * df(x)
    return x


def newton_1d(df, d2f, x0: float, steps: int) -> list[float]:
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - df(xs[-1]) / d2f(xs[-1]))
    return xs


# ---------------------------------------------------------------- constrained optimization
def budget_allocation(a: float, b: float, budget: float) -> tuple[float, float, float]:
    """Maximize a*log(1+x) + b*log(1+y) subject to x + y = budget (interior solution).
    Stationarity a/(1+x) = b/(1+y) = lam gives (1+x) = a(budget+2)/(a+b)."""
    x = a * (budget + 2) / (a + b) - 1
    return x, budget - x, a / (1 + x)


def budget_value(a: float, b: float, budget: float) -> float:
    x, y, _ = budget_allocation(a, b, budget)
    return a * math.log1p(x) + b * math.log1p(y)


# ---------------------------------------------------------------- stochastic gradient descent
def sgd_running_mean(data: list[float]) -> list[float]:
    """SGD on f(w) = 1/2 mean (w - x_i)^2 visiting the data once with step 1/t: w_t is the mean of
    the first t values."""
    w, path = 0.0, []
    for t, x in enumerate(data, start=1):
        w -= (1 / t) * (w - x)
        path.append(w)
    return path


def minibatch_gradient_variance(n: int = 1000, batch_sizes=(1, 10, 100), reps: int = 4000,
                                seed: int = 0) -> dict[int, float]:
    """Variance of the mini-batch gradient of 1/2 mean (w - x_i)^2 at w = 0 (sampled with
    replacement), compared across batch sizes."""
    rng = random.Random(seed)
    data = [rng.gauss(0, 1) for _ in range(n)]
    out = {}
    for b in batch_sizes:
        grads = [-sum(rng.choices(data, k=b)) / b for _ in range(reps)]
        m = sum(grads) / reps
        out[b] = sum((g - m) ** 2 for g in grads) / (reps - 1)
    pop_mean = sum(data) / n
    out[0] = sum((x - pop_mean) ** 2 for x in data) / n       # per-example gradient variance
    return out
