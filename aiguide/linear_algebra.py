"""Linear algebra (chapter: Linear Algebra).

Pure standard library: vectors are lists, matrices are lists of rows. The functions are written for
clarity on the small examples of the chapter, not for speed; the tests cross-check them against NumPy.
"""
import itertools
import math


# ---------------------------------------------------------------- vectors
def dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def norm(u: list[float], p: float = 2) -> float:
    if p == math.inf:
        return max(abs(a) for a in u)
    return sum(abs(a) ** p for a in u) ** (1 / p)


def cosine(u: list[float], v: list[float]) -> float:
    """Cosine of the angle between u and v: the dot product of the two unit vectors."""
    return dot(u, v) / (norm(u) * norm(v))


def count_vector(doc: str, vocab: list[str]) -> list[int]:
    words = doc.lower().split()
    return [words.count(w) for w in vocab]


# ---------------------------------------------------------------- matrices
def transpose(a: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*a)]


def matmul(a, b):
    """View 1: entry (i, k) is the dot product of row i of a and column k of b."""
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def matmul_columns(a, b):
    """View 2: column k of the product is a combination of the columns of a, weighted by column k of b."""
    cols = [[sum(a[i][j] * b[j][k] for j in range(len(b))) for i in range(len(a))]
            for k in range(len(b[0]))]
    return transpose(cols)


def matmul_outer(a, b):
    """View 4: the product is the sum over j of (column j of a) times (row j of b)."""
    out = [[0.0] * len(b[0]) for _ in a]
    for j in range(len(b)):
        for i in range(len(a)):
            for k in range(len(b[0])):
                out[i][k] += a[i][j] * b[j][k]
    return out


def inverse_2x2(a):
    (p, q), (r, s) = a
    det = p * s - q * r
    return [[s / det, -q / det], [-r / det, p / det]]


def rank(a, tol: float = 1e-10) -> int:
    """Rank by Gaussian elimination with partial pivoting: the number of nonzero pivots."""
    m = [row[:] for row in a]
    r = 0
    for c in range(len(m[0])):
        piv = max(range(r, len(m)), key=lambda i: abs(m[i][c]), default=None)
        if piv is None or abs(m[piv][c]) < tol:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(r + 1, len(m)):
            f = m[i][c] / m[r][c]
            m[i] = [x - f * y for x, y in zip(m[i], m[r])]
        r += 1
        if r == len(m):
            break
    return r


def solve(a, b):
    """Solve a x = b for a square, invertible a by Gaussian elimination with partial pivoting."""
    n = len(a)
    m = [row[:] + [bi] for row, bi in zip(a, b)]
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(m[i][c]))
        m[c], m[piv] = m[piv], m[c]
        for i in range(c + 1, n):
            f = m[i][c] / m[c][c]
            m[i] = [x - f * y for x, y in zip(m[i], m[c])]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def least_squares(x, y):
    """Coefficients minimizing ||x c - y||^2 via the normal equations x^T x c = x^T y."""
    xt = transpose(x)
    return solve(matmul(xt, x), [dot(row, y) for row in xt])


# ---------------------------------------------------------------- eigenvalues and SVD
def jacobi_eigen(s, sweeps: int = 50):
    """Eigenvalues and eigenvectors of a symmetric matrix by Jacobi rotations: each rotation zeroes
    one off-diagonal entry. Returns (values, vectors) sorted by decreasing value; vectors[k] is a
    unit eigenvector."""
    n = len(s)
    a = [row[:] for row in s]
    v = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-24:
            break
        for p, q in itertools.combinations(range(n), 2):
            if abs(a[p][q]) < 1e-30:
                continue
            theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
            t = math.copysign(1, theta) / (abs(theta) + math.sqrt(theta * theta + 1))
            c = 1 / math.sqrt(t * t + 1)
            sn = t * c
            for k in range(n):                      # rotate columns p and q
                akp, akq = a[k][p], a[k][q]
                a[k][p], a[k][q] = c * akp - sn * akq, sn * akp + c * akq
            for k in range(n):                      # rotate rows p and q
                apk, aqk = a[p][k], a[q][k]
                a[p][k], a[q][k] = c * apk - sn * aqk, sn * apk + c * aqk
            for k in range(n):
                vkp, vkq = v[k][p], v[k][q]
                v[k][p], v[k][q] = c * vkp - sn * vkq, sn * vkp + c * vkq
    order = sorted(range(n), key=lambda i: -a[i][i])
    return [a[i][i] for i in order], [[v[k][i] for k in range(n)] for i in order]


def power_iteration(a, x0, steps: int) -> list[list[float]]:
    """Repeatedly multiply by a and normalize; returns the iterates."""
    xs = [x0]
    for _ in range(steps):
        y = [dot(row, xs[-1]) for row in a]
        n = norm(y)
        xs.append([yi / n for yi in y])
    return xs


def svd(a):
    """Singular values and vectors from the eigen-decomposition of a^T a (fine for small,
    well-conditioned examples): sigma_k = sqrt(lambda_k), v_k eigenvectors, u_k = a v_k / sigma_k."""
    lam, vs = jacobi_eigen(matmul(transpose(a), a))
    sig = [math.sqrt(max(l, 0.0)) for l in lam]
    us = [[dot(row, v) / s for row in a] if s > 1e-12 else None for v, s in zip(vs, sig)]
    return us, sig, vs


def low_rank(a, k: int):
    """Best rank-k approximation: keep the k largest singular triplets (Eckart-Young)."""
    us, sig, vs = svd(a)
    return [[sum(sig[r] * us[r][i] * vs[r][j] for r in range(k)) for j in range(len(a[0]))]
            for i in range(len(a))]


def frobenius(a) -> float:
    return math.sqrt(sum(x * x for row in a for x in row))


# ---------------------------------------------------------------- tensors
def einsum(spec: str, x, y):
    """Two-operand einsum on nested lists, e.g. 'ij,jk->ik'. Every index letter gets a size from
    the operands; output entries sum the products over the letters missing from the output."""
    ins, out = spec.split("->")
    sx, sy = ins.split(",")
    size = {}

    def shape(t, letters):
        for ch in letters:
            size[ch] = len(t)
            t = t[0] if isinstance(t, list) and t else t

    shape(x, sx)
    shape(y, sy)

    def get(t, letters, idx):
        for ch in letters:
            t = t[idx[ch]]
        return t

    summed = [ch for ch in size if ch not in out]

    def build(prefix, idx):
        if len(prefix) == len(out):
            total = 0.0
            for combo in itertools.product(*(range(size[ch]) for ch in summed)):
                full = {**idx, **dict(zip(summed, combo))}
                total += get(x, sx, full) * get(y, sy, full)
            return total
        ch = out[len(prefix)]
        return [build(prefix + ch, {**idx, ch: i}) for i in range(size[ch])]

    return build("", {})
