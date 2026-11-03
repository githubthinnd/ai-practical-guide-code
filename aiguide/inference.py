"""Inference and decoding with LLMs (chapter: Inference and Decoding with LLMs).

Decoding experiments reuse the synthetic language of aiguide.pretraining: a second-order Markov chain over 16 tokens
whose true next-token distribution is known. Generated text can therefore be judged against the real language
(its mean negative log-likelihood under the true source, whose expectation for natural text is the entropy rate),
beam search can be compared with the exact most likely sequence, speculative sampling with an exactly computed
acceptance rate, and constrained decoding with the exact conditional distribution. The KV cache is written out for
the small GPT of aiguide.mini_gpt. Requires numpy and torch.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from aiguide import pretraining as pt


# ---------------------------------------------- listings
def filter_logits(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Temperature, then top-k, then top-p (nucleus) on (B, V)
    logits. Removed tokens get -inf; sampling renormalizes."""
    z = logits / temperature
    if top_k:
        kth = z.topk(top_k, dim=-1).values[:, -1:]
        z = z.masked_fill(z < kth, float("-inf"))
    if top_p < 1.0:
        p, order = z.softmax(-1).sort(dim=-1, descending=True)
        drop = p.cumsum(-1) - p >= top_p    # mass before token
        drop = drop.scatter(-1, order, drop)
        z = z.masked_fill(drop, float("-inf"))
    return z


@torch.no_grad()
def generate(model, prompt, n_new, pick, use_cache=True):
    """Autoregressive loop: prefill the prompt in one call, then
    one call per new token (or rerun everything, no cache)."""
    cache = new_cache(model) if use_cache else None
    logits = forward(model, prompt, cache)
    out = prompt
    for _ in range(n_new):
        nxt = pick(logits[:, -1])               # (B,) tokens
        out = torch.cat([out, nxt[:, None]], dim=1)
        inp = nxt[:, None] if use_cache else out
        logits = forward(model, inp, cache)
    return out


def cached_attention(attn, x, cache, layer):
    """Self-attention of new positions x (B, t, C): keys and
    values of earlier positions come from the cache."""
    B, t, C = x.shape
    h, dh = attn.n_head, attn.d_head
    q, k, v = (z.view(B, t, h, dh).transpose(1, 2)
               for z in attn.qkv(x).split(C, dim=2))
    if cache[layer] is not None:              # (B, h, n0, dh)
        k = torch.cat([cache[layer][0], k], dim=2)
        v = torch.cat([cache[layer][1], v], dim=2)
    cache[layer] = (k, v)
    n = k.shape[2]                            # n0 + t positions
    s = q @ k.transpose(-2, -1) / math.sqrt(dh)
    mask = torch.ones(t, n, dtype=torch.bool).tril(n - t)
    s = s.masked_fill(~mask, float("-inf"))
    y = s.softmax(-1) @ v
    return attn.proj(y.transpose(1, 2).reshape(B, t, C))


def kv_cache_bytes(n_layer, n_kv_head, d_head, tokens,
                   bytes_per_value=2):
    """KV cache size: a key and a value vector per layer, per
    key-value head, per token held in the cache."""
    return 2 * n_layer * n_kv_head * d_head * tokens * bytes_per_value


def speculative_round(p_fn, q_fn, ctx, gamma, rng):
    """Draft q proposes gamma tokens; target p scores all of
    them in one call. Output tokens follow p exactly."""
    c, drafts, qs = list(ctx), [], []
    for _ in range(gamma):
        q = q_fn(c)
        drafts.append(rng.choice(len(q), p=q))
        qs.append(q)
        c.append(drafts[-1])
    ps = [p_fn(list(ctx) + drafts[:i]) for i in range(gamma + 1)]
    for i, x in enumerate(drafts):
        if rng.random() >= min(1.0, ps[i][x] / qs[i][x]):
            r = np.maximum(ps[i] - qs[i], 0.0)       # residual
            return drafts[:i] + [rng.choice(len(r), p=r / r.sum())]
    return drafts + [rng.choice(len(ps[-1]), p=ps[-1])]


def masked_step(probs, allowed):
    """Constrained decoding: zero the tokens the grammar forbids
    in the current state, then renormalize."""
    p = np.where(allowed, probs, 0.0)
    return p / p.sum()


def decode_step_seconds(n_params, batch, kv_bytes_read,
                        peak_flops, bandwidth, bytes_per_param=2):
    """Roofline time of one decode step: the larger of compute
    time and the time to read weights plus KV cache."""
    flops = 2 * n_params * batch
    bytes_moved = n_params * bytes_per_param + kv_bytes_read
    return max(flops / peak_flops, bytes_moved / bandwidth)


# ---------------------------------------------- helpers
def forward(model, idx: torch.Tensor, cache: list | None = None) -> torch.Tensor:
    """Logits of a mini_gpt.GPT for new tokens idx (B, t). With a cache (one slot per layer, initially None), the
    new tokens are placed after the cached positions and only they are computed."""
    if cache is None:
        return model(idx)[0]
    n0 = 0 if cache[0] is None else cache[0][0].shape[2]
    t = idx.shape[1]
    assert n0 + t <= model.cfg.block_size, "context window exceeded"
    x = model.tok(idx) + model.pos(torch.arange(n0, n0 + t))
    for i, blk in enumerate(model.blocks):
        x = x + cached_attention(blk.attn, blk.ln1(x), cache, i)
        x = x + blk.mlp(blk.ln2(x))
    return model.head(model.ln_f(x))


def new_cache(model) -> list:
    return [None] * len(model.blocks)


def picker(temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, greedy: bool = False,
           gen: torch.Generator | None = None):
    """A function (B, V) logits -> (B,) next tokens for one decoding strategy."""
    def pick(logits):
        if greedy:
            return logits.argmax(-1)
        z = filter_logits(logits, temperature, top_k, top_p)
        return torch.multinomial(z.softmax(-1), 1, generator=gen)[:, 0]
    return pick


def positions_processed(prompt_len: int, n_new: int, use_cache: bool) -> int:
    """Token positions pushed through the network to generate n_new tokens (the last call's logits are not used,
    matching `generate`)."""
    if use_cache:
        return prompt_len + n_new
    return sum(prompt_len + i for i in range(n_new + 1))


# ---------------------------------------------- the chapter's model
T_CTX = 64


def chapter_model(lang: pt.Language | None = None):
    """The GPT used for decoding: 2 layers, width 64, context 64, trained on 2^21 tokens of the chapter's language."""
    lang = lang or pt.Language()
    model, n = pt.train_gpt(lang.train[: 2 ** 21 + 1], 64, n_layer=2, T=T_CTX, B=8, seed=0)
    return model, n


def cache_check(model, seed: int = 0) -> dict:
    """Greedy and sampled generations with and without the cache; the largest logit difference."""
    torch.manual_seed(seed)
    prompt = torch.randint(0, pt.V, (4, 8))
    with pt.one_thread():
        a = generate(model, prompt, 56, picker(greedy=True), use_cache=True)
        b = generate(model, prompt, 56, picker(greedy=True), use_cache=False)
        full = model(a)[0]
        cache = new_cache(model)
        step = [forward(model, a[:, :8], cache)]
        for t in range(8, a.shape[1]):
            step.append(forward(model, a[:, t:t + 1], cache))
        diff = (torch.cat(step, dim=1) - full).abs().max().item()
    return {"same_tokens": bool(torch.equal(a, b)), "max_logit_diff": diff}


def cache_timing(d_model: int = 256, n_layer: int = 4, ctx: int = 512, prompt_len: int = 64, reps: int = 3) -> dict:
    """Wall-clock time to generate ctx - prompt_len tokens with and without the cache (random weights; machine
    dependent). Also the exact number of token positions processed."""
    from aiguide.mini_gpt import GPT, GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(pt.V, ctx, n_layer, d_model // 32, d_model)).eval()
    prompt = torch.randint(0, pt.V, (1, prompt_len))
    n_new = ctx - prompt_len - 1
    out = {}
    with pt.one_thread():
        for use in (True, False):
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                generate(model, prompt, n_new, picker(greedy=True), use_cache=use)
                best = min(best, time.perf_counter() - t0)
            out["cached" if use else "naive"] = best
    out["positions_cached"] = positions_processed(prompt_len, n_new, True)
    out["positions_naive"] = positions_processed(prompt_len, n_new, False)
    out["n_new"] = n_new
    return out


# ---------------------------------------------- decoding strategies judged by the true language
RARE = 1e-3   # a token is an "error" if the true language gives it probability below this in its context


def true_probs(P: np.ndarray, seqs: np.ndarray, start: int = 2) -> np.ndarray:
    """p_true(x_t | x_{t-2}, x_{t-1}) for every position t >= start of every sequence."""
    x = np.asarray(seqs)
    return P[x[:, start - 2:-2], x[:, start - 1:-1], x[:, start:]]


def natural_error_rate(P: np.ndarray, eps: float = RARE) -> float:
    """Exact rate at which the language itself emits tokens of true probability below eps."""
    return float((stationary_pairs(P)[:, :, None] * np.where(P < eps, P, 0.0)).sum())


def stationary_pairs(P: np.ndarray) -> np.ndarray:
    """Stationary distribution pi[a, b] of the previous two tokens."""
    S = pt.V * pt.V
    T = np.zeros((S, S))
    for a in range(pt.V):
        for b in range(pt.V):
            T[a * pt.V + b, b * pt.V:(b + 1) * pt.V] = P[a, b]
    pi = np.full(S, 1 / S)
    for _ in range(5000):
        pi = pi @ T
    return pi.reshape(pt.V, pt.V)


def repeat_rate(seqs: np.ndarray, n: int = 4, start: int = 2) -> float:
    """Fraction of n-grams in the generated part that already occurred earlier in the same sequence."""
    rep = tot = 0
    for s in np.asarray(seqs):
        seen = set()
        for i in range(start, len(s) - n + 1):
            g = tuple(s[i:i + n])
            rep += g in seen
            tot += 1
            seen.add(g)
    return rep / tot


def distinct_trigrams(seqs: np.ndarray, start: int = 2) -> int:
    """Number of different trigrams in the generated parts of all sequences (16^3 = 4096 are possible)."""
    return len({tuple(s[i:i + 3]) for s in np.asarray(seqs) for i in range(start, len(s) - 2)})


def source_continuations(P: np.ndarray, prompts: np.ndarray, n_new: int, seed: int) -> np.ndarray:
    """Continue each 2-token prompt by sampling the true source: text of the language itself."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(prompts), 2 + n_new), dtype=np.int64)
    out[:, :2] = prompts
    cdf = P.cumsum(-1)
    for t in range(2, 2 + n_new):
        u = rng.random(len(prompts))
        c = cdf[out[:, t - 2], out[:, t - 1]]
        out[:, t] = np.minimum((c < u[:, None]).sum(1), pt.V - 1)
    return out


def chapter_prompts(lang: pt.Language, n: int = 1024, seed: int = 0) -> np.ndarray:
    """n two-token prompts taken from random positions of the test stream."""
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, len(lang.test) - 2, n)
    return np.stack([lang.test[pos], lang.test[pos + 1]], axis=1)


STRATEGIES = (
    ("greedy", dict(greedy=True)),
    ("T=0.5", dict(temperature=0.5)),
    ("T=1", dict(temperature=1.0)),
    ("T=1.5", dict(temperature=1.5)),
    ("top-k=2", dict(top_k=2)),
    ("top-k=4", dict(top_k=4)),
    ("top-p=0.9", dict(top_p=0.9)),
    ("top-p=0.95", dict(top_p=0.95)),
)


def strategy_metrics(seqs: np.ndarray, P: np.ndarray) -> dict:
    """Error rate (true probability < RARE), mean -ln p_true over the other tokens, repeated 4-grams, distinct
    trigrams."""
    p = true_probs(P, seqs)
    ok = p >= RARE
    return {"error": float((~ok).mean()), "nll": float(-np.log(p[ok]).mean()),
            "repeat": repeat_rate(seqs), "distinct": distinct_trigrams(seqs)}


def decoding_table(model, lang: pt.Language, n: int = 1024, seed: int = 0) -> dict:
    """Each strategy continues the same n prompts to the full context (62 new tokens) with the chapter's GPT; the
    generations are judged by the true language. Row 'source' is the language's own continuation."""
    prompts = chapter_prompts(lang, n, seed)
    out = {"source": strategy_metrics(source_continuations(lang.P, prompts, T_CTX - 2, seed), lang.P)}
    with pt.one_thread():
        for name, kw in STRATEGIES:
            g = torch.Generator().manual_seed(seed)
            seqs = generate(model, torch.from_numpy(prompts), T_CTX - 2, picker(gen=g, **kw)).numpy()
            out[name] = strategy_metrics(seqs, lang.P)
    return out


TEMPS = (0.5, 0.75, 1.0, 1.25, 1.5)
TOP_PS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0)


def tradeoff_curves(model, lang: pt.Language, n: int = 1024, seed: int = 0) -> dict:
    """(repeat rate in %, error rate in per mille) for a temperature sweep and a top-p sweep (temperature 1), for
    the figure."""
    prompts = torch.from_numpy(chapter_prompts(lang, n, seed))
    out = {"temperature": [], "top_p": []}
    with pt.one_thread():
        for key, values in (("temperature", TEMPS), ("top_p", TOP_PS)):
            for v in values:
                g = torch.Generator().manual_seed(seed)
                kw = {"temperature": v} if key == "temperature" else {"top_p": v}
                m = strategy_metrics(generate(model, prompts, T_CTX - 2, picker(gen=g, **kw)).numpy(), lang.P)
                out[key].append((v, round(100 * m["repeat"], 2), round(1000 * m["error"], 2)))
    return out


def model_tail_mass(model, lang: pt.Language, windows: int = 500) -> float:
    """Mean probability the model (temperature 1) gives to tokens whose true probability is below RARE, on test
    contexts: the error rate that pure sampling should show."""
    seq = torch.from_numpy(lang.test[: windows * T_CTX + 1])
    x = seq[:-1].view(windows, T_CTX)
    with torch.no_grad(), pt.one_thread():
        q = model(x)[0].softmax(-1)[:, 1:]                     # predictions for positions 2..T_CTX
    xa, xb = x[:, :-1].numpy(), x[:, 1:].numpy()
    rare = torch.from_numpy(lang.P[xa, xb] < RARE)
    return float((q * rare).sum(-1).mean())


def greedy_cycles(P: np.ndarray) -> list:
    """Greedy decoding of the true source is a deterministic map on the 256 states (previous two tokens), so every
    start ends in a cycle. Returns (cycle length, number of starts that reach it, longest transient)."""
    nxt = P.argmax(-1)
    found = {}
    for a in range(pt.V):
        for b in range(pt.V):
            seen, s, t = {}, (a, b), 0
            while s not in seen:
                seen[s] = t
                s, t = (s[1], int(nxt[s])), t + 1
            cyc, u = [], s
            for _ in range(t - seen[s]):
                cyc.append(u)
                u = (u[1], int(nxt[u]))
            key = frozenset(cyc)
            found.setdefault(key, []).append(seen[s])
    return sorted(((len(k), len(v), max(v)) for k, v in found.items()), reverse=True)


def periodic_fraction(seqs: np.ndarray, tail: int = 24, max_period: int = 12) -> float:
    """Fraction of sequences whose last `tail` tokens repeat with some period <= max_period."""
    def periodic(s):
        z = s[-tail:]
        return any(np.array_equal(z[p:], z[:-p]) for p in range(1, max_period + 1))
    return float(np.mean([periodic(s) for s in np.asarray(seqs)]))


def viterbi(P: np.ndarray, prompt, L: int) -> float:
    """Exact largest log-probability of any L-token continuation (dynamic programming over the 256 states)."""
    lp = np.log(P)
    best = np.full((pt.V, pt.V), -np.inf)
    best[prompt[0], prompt[1]] = 0.0
    for _ in range(L):
        cand = best[:, :, None] + lp                       # (a, b, c): state (a, b) -> (b, c)
        best = cand.max(axis=0)
    return float(best.max())


def beam_search(P: np.ndarray, prompt, L: int, width: int) -> float:
    """Log-probability of the best continuation kept by beam search of the given width (width 1 = greedy)."""
    lp = np.log(P)
    beams = [(0.0, tuple(prompt))]
    for _ in range(L):
        cand = [(s + lp[q[-2], q[-1], c], q + (c,)) for s, q in beams for c in range(pt.V)]
        cand.sort(key=lambda z: -z[0])
        beams = cand[:width]
    return beams[0][0]


def beam_table(P: np.ndarray, L: int = 10, widths=(1, 2, 4, 8)) -> dict:
    """Over all 256 two-token prompts: mean gap (nats) to the exact optimum and share of prompts where the optimum is
    found, per beam width."""
    exact = {(a, b): viterbi(P, (a, b), L) for a in range(pt.V) for b in range(pt.V)}
    out = {}
    for w in widths:
        gaps = np.array([exact[k] - beam_search(P, k, L, w) for k in exact])
        out[w] = {"gap": float(gaps.mean()), "optimal": float(np.mean(gaps < 1e-9))}
    out["exact_mean"] = float(np.mean(list(exact.values())))
    return out


# ---------------------------------------------- speculative sampling with an exact acceptance rate
def ngram_drafts(P: np.ndarray) -> dict:
    """Draft models derived exactly from the source: unigram (stationary token distribution) and bigram
    p(x_t | x_{t-1}) under the stationary distribution of the previous two tokens."""
    pi = stationary_pairs(P)
    bigram = np.einsum("ab,abc->bc", pi, P) / pi.sum(0)[:, None]
    unigram = np.einsum("ab,abc->c", pi, P)
    return {"unigram": unigram, "bigram": bigram}


def acceptance_rate(P: np.ndarray, draft: str) -> float:
    """alpha = E_pi[sum_x min(p(x | a, b), q(x | context))]: the probability that one drafted token is accepted."""
    q = ngram_drafts(P)[draft]
    Q = np.broadcast_to(q, P.shape) if q.ndim == 1 else np.broadcast_to(q[None], P.shape)
    return float((stationary_pairs(P) * np.minimum(P, Q).sum(-1)).sum())


def expected_tokens(alpha: float, gamma: int) -> float:
    """Expected tokens per target call when each draft is accepted independently with probability alpha:
    (1 - alpha^(gamma + 1)) / (1 - alpha)."""
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def speculative_run(P: np.ndarray, draft: str, gamma: int, n_tokens: int = 20000, seed: int = 0) -> dict:
    """Generate n_tokens with speculative sampling (target = true source); tokens per target call and the total
    variation distance between the output's trigram frequencies and the exact stationary trigram distribution."""
    q = ngram_drafts(P)[draft]
    q_fn = (lambda c: q) if q.ndim == 1 else (lambda c: q[c[-1]])
    p_fn = lambda c: P[c[-2], c[-1]]
    rng = np.random.default_rng(seed)
    out = [int(x) for x in pt.sample(P, 2, seed)]
    calls = 0
    while len(out) < n_tokens + 2:
        out += [int(x) for x in speculative_round(p_fn, q_fn, out[-2:], gamma, rng)]
        calls += 1
    out = np.array(out[: n_tokens + 2])
    return {"tokens_per_call": n_tokens / calls, "tv": trigram_tv(P, out)}


def trigram_tv(P: np.ndarray, x: np.ndarray) -> float:
    """Total variation between empirical trigram frequencies of x and the exact stationary trigram distribution."""
    exact = stationary_pairs(P)[:, :, None] * P
    emp = np.zeros_like(exact)
    np.add.at(emp, (x[:-2], x[1:-1], x[2:]), 1)
    return float(0.5 * np.abs(emp / emp.sum() - exact).sum())


def speculative_table(P: np.ndarray, gammas=(1, 2, 4, 8), n_tokens: int = 20000) -> dict:
    out = {"plain_tv": trigram_tv(P, pt.sample(P, n_tokens + 2, seed=7))}
    for draft in ("unigram", "bigram"):
        a = acceptance_rate(P, draft)
        out[draft] = {"alpha": a, "rows": [(g, expected_tokens(a, g), speculative_run(P, draft, g, n_tokens))
                                           for g in gammas]}
    return out


# ---------------------------------------------- constrained decoding against the exact conditional distribution
FORBIDDEN = (12, 13, 14, 15)
END = 10


def allowed_matrix(kind: str, L: int) -> np.ndarray:
    """A[t, x] = 1 if token x may appear at position t of a length-L continuation. 'local': tokens 12-15 are never
    allowed (a forbidden character class). 'final': the last token must be END (a closing delimiter)."""
    A = np.ones((L, pt.V))
    if kind == "local":
        A[:, list(FORBIDDEN)] = 0
    else:
        A[L - 1] = 0
        A[L - 1, END] = 1
    return A


def _normalize(m: np.ndarray) -> np.ndarray:
    s = m.sum(-1, keepdims=True)
    return np.divide(m, s, out=np.zeros_like(m), where=s > 0)


def constrained_kl(P: np.ndarray, kind: str, L: int = 8, start: np.ndarray | None = None) -> dict:
    """Exact comparison over 2-token prompts drawn from the stationary distribution (or from `start`). p_valid: probability that an
    unconstrained sample satisfies the constraint. kl: KL(masked sampler || exact conditional distribution) over
    whole continuations (nats). last_nll: mean -ln p_true of the last token under each sampler."""
    A = allowed_matrix(kind, L)
    beta = [None] * (L + 1)                      # beta[t][a, b] = P(positions t.. valid | previous tokens a, b)
    beta[L] = np.ones((pt.V, pt.V))
    for t in range(L - 1, -1, -1):
        beta[t] = np.einsum("abc,c,bc->ab", P, A[t], beta[t + 1])
    pi = stationary_pairs(P) if start is None else start
    out = {"p_valid": float((pi * beta[0]).sum()), "kl": 0.0}
    dq, dr = pi.copy(), pi * beta[0] / (pi * beta[0]).sum()      # state distributions of the two samplers
    for t in range(L):
        q = _normalize(P * A[t])                                   # masked step
        r = _normalize(P * A[t] * beta[t + 1][None])               # exact conditional step
        assert not ((dq[..., None] > 0) & (q > 0) & (r == 0)).any(), "exact conditional underflowed"
        ratio = np.divide(q, r, out=np.ones_like(q), where=(q > 0) & (r > 0))
        out["kl"] += float((dq * (q * np.log(ratio)).sum(-1)).sum())
        if t == L - 1:
            nll = -np.log(np.where(P > 0, P, 1.0))
            out["last_nll_masked"] = float((dq * (q * nll).sum(-1)).sum())
            out["last_nll_exact"] = float((dr * (r * nll).sum(-1)).sum())
        dq, dr = np.einsum("ab,abc->bc", dq, q), np.einsum("ab,abc->bc", dr, r)
    return out


def masked_samples_valid(P: np.ndarray, kind: str, L: int = 8, n: int = 2000, seed: int = 0) -> float:
    """Share of masked-sampler outputs (from stationary prompts) that satisfy the constraint: always 1."""
    A = allowed_matrix(kind, L).astype(bool)
    rng = np.random.default_rng(seed)
    starts = pt.sample(P, 2 * n + 1000, seed)[1000:]
    ok = 0
    for i in range(n):
        c = [int(starts[2 * i]), int(starts[2 * i + 1])]
        for t in range(L):
            c.append(int(rng.choice(pt.V, p=masked_step(P[c[-2], c[-1]], A[t]))))
        ok += all(A[t, x] for t, x in enumerate(c[2:]))
    return ok / n


# ---------------------------------------------- batching
def batching_sim(lengths, slots: int) -> dict:
    """Decode steps needed to finish requests of the given output lengths with `slots` sequences per step.
    Static: fixed groups that wait for their longest member. Continuous: a finished slot takes the next request
    at the next step. Returns steps, slot utilization and mean completion step for both."""
    lengths = list(lengths)
    out = {}
    t, done = 0, []
    for i in range(0, len(lengths), slots):
        group = lengths[i:i + slots]
        done += [t + g for g in group]
        t += max(group)
    out["static"] = {"steps": t, "util": sum(lengths) / (t * slots), "mean_done": float(np.mean(done))}
    free = [0] * slots                       # step at which each slot becomes free
    done = []
    for g in lengths:
        k = int(np.argmin(free))
        free[k] += g
        done.append(free[k])
    T = max(free)
    out["continuous"] = {"steps": T, "util": sum(lengths) / (T * slots), "mean_done": float(np.mean(done))}
    return out


def request_lengths(n: int = 256, mean: float = 64, cap: int = 512, seed: int = 0) -> np.ndarray:
    """Output lengths of n requests: geometric with the given mean, capped (most answers short, a few long)."""
    rng = np.random.default_rng(seed)
    return np.minimum(rng.geometric(1 / mean, n), cap)


# ---------------------------------------------- roofline: prefill, decode, throughput
def matmul_throughput(d: int = 2048, batches=(1, 4, 16, 64, 256), reps: int = 20) -> dict:
    """GFLOP/s of W (d x d) @ X (d x b) on one CPU thread for each b: b = 1 is a decode step, large b is a prefill.
    Machine dependent; only the trend is asserted by the tests."""
    torch.manual_seed(0)
    W = torch.randn(d, d)
    out = {}
    with pt.one_thread():
        for b in batches:
            X = torch.randn(d, b)
            W @ X
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                W @ X
                best = min(best, time.perf_counter() - t0)
            out[b] = 2 * d * d * b / best / 1e9
    return out


GPU = {"peak_flops": 300e12, "bandwidth": 2.0e12, "memory": 80e9}          # hypothetical accelerator G
LLAMA7B = {"n_params": 6.7e9, "n_layer": 32, "n_head": 32, "d_head": 128}   # LLaMA 6.7B (Touvron et al., Table 2)


def serving_curve(ctx: int = 2048, n_kv_head: int = 32, gpu: dict = GPU, model: dict = LLAMA7B) -> list:
    """(batch, step time ms, throughput tokens/s) for batch = 1, 2, 4, ... and the largest batch whose weights plus
    KV cache (fp16, every sequence at length ctx) fit in memory."""
    per_seq = kv_cache_bytes(model["n_layer"], n_kv_head, model["d_head"], ctx)
    bmax = max_batch(ctx, n_kv_head, gpu, model)
    batches = [2 ** i for i in range(12) if 2 ** i < bmax] + [bmax]
    rows = []
    for b in batches:
        s = decode_step_seconds(model["n_params"], b, b * per_seq, gpu["peak_flops"], gpu["bandwidth"])
        rows.append((b, s * 1e3, b / s))
    return rows


def max_batch(ctx: int = 2048, n_kv_head: int = 32, gpu: dict = GPU, model: dict = LLAMA7B) -> int:
    per_seq = kv_cache_bytes(model["n_layer"], n_kv_head, model["d_head"], ctx)
    return int((gpu["memory"] - 2 * model["n_params"]) // per_seq)


def phase_timing(d_model: int = 256, n_layer: int = 4, ctx: int = 512, prompt_len: int = 448, reps: int = 5) -> dict:
    """Machine-dependent wall-clock time per token of the two phases on one CPU thread (random weights): prefill of
    prompt_len tokens in one call, and decode steps of one token each with the cache."""
    from aiguide.mini_gpt import GPT, GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(pt.V, ctx, n_layer, d_model // 32, d_model)).eval()
    prompt = torch.randint(0, pt.V, (1, prompt_len))
    n_dec = ctx - prompt_len
    best_p = best_d = float("inf")
    with torch.no_grad(), pt.one_thread():
        for _ in range(reps):
            cache = new_cache(model)
            t0 = time.perf_counter()
            forward(model, prompt, cache)
            t1 = time.perf_counter()
            for i in range(n_dec):
                forward(model, prompt[:, i:i + 1], cache)
            t2 = time.perf_counter()
            best_p, best_d = min(best_p, t1 - t0), min(best_d, t2 - t1)
    return {"prefill_per_token": best_p / prompt_len, "decode_per_token": best_d / n_dec}
