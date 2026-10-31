"""Attention by hand (chapter: The Transformer architecture).

Pure standard library: these functions reproduce the worked examples of the chapter exactly.
The PyTorch implementation used for training lives in aiguide/mini_gpt.py.
"""
import math
import random

from aiguide.numerics import softmax


def matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def transpose(A: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*A)]


def attention(Q, K, V, causal: bool = False):
    """Scaled dot-product attention softmax(Q K^T / sqrt(d_k) [+ mask]) V.

    Returns (scores, weights, output). With causal=True, position i may attend only to j <= i.
    """
    d_k = len(K[0])
    scores = [[s / math.sqrt(d_k) for s in row] for row in matmul(Q, transpose(K))]
    weights = []
    for i, row in enumerate(scores):
        if causal:
            # -inf before the softmax <=> weight exactly 0 for future positions
            visible = softmax(row[: i + 1])
            weights.append(visible + [0.0] * (len(row) - i - 1))
        else:
            weights.append(softmax(row))
    return scores, weights, matmul(weights, V)


def dot_product_variance(d_k: int, samples: int, seed: int = 0) -> tuple[float, float]:
    """Monte Carlo variance of q.k and of q.k / sqrt(d_k) for q, k with i.i.d. N(0, 1) entries."""
    rng = random.Random(seed)
    raw = []
    for _ in range(samples):
        raw.append(sum(rng.gauss(0, 1) * rng.gauss(0, 1) for _ in range(d_k)))
    mean = sum(raw) / samples
    var = sum((x - mean) ** 2 for x in raw) / (samples - 1)
    return var, var / d_k


def sinusoidal_encoding(pos: int, d_model: int) -> list[float]:
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""
    out = []
    for i in range(d_model // 2):
        angle = pos / 10000 ** (2 * i / d_model)
        out += [math.sin(angle), math.cos(angle)]
    return out


def rope(x: list[float], pos: int, base: float = 10000.0) -> list[float]:
    """Rotary position embedding: rotate each pair (x[2i], x[2i+1]) by pos * base^(-2i/d)."""
    d, out = len(x), []
    for i in range(d // 2):
        theta = pos * base ** (-2 * i / d)
        c, s = math.cos(theta), math.sin(theta)
        a, b = x[2 * i], x[2 * i + 1]
        out += [a * c - b * s, a * s + b * c]
    return out


def gpt_param_count(vocab: int, ctx: int, d: int, layers: int) -> int:
    """Parameters of a GPT-2-style model: learned positions, pre-LN blocks, tied output layer.

    Per block: attention 4(d^2 + d), MLP with width 4d 8d^2 + 5d, two LayerNorms 4d.
    """
    block = 12 * d * d + 13 * d
    return vocab * d + ctx * d + layers * block + 2 * d


def attention_matrix_bytes(seq_len: int, heads: int, bytes_per_value: int) -> int:
    """Memory of the materialized attention weights of ONE layer for ONE sequence."""
    return seq_len * seq_len * heads * bytes_per_value


def layer_flops(seq_len: int, d: int) -> tuple[int, int]:
    """Forward FLOPs of one block for one sequence: (attention matmuls, dense layers).

    QK^T and AV cost 2 n^2 d each; the four d x d projections cost 8 n d^2; the MLP 16 n d^2.
    """
    return 4 * seq_len * seq_len * d, 24 * seq_len * d * d
