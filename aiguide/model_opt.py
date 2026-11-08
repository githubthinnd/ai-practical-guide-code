"""Model optimization: quantization, pruning, distillation, fusion and caching (chapter: Model Optimization).

Experiments reuse the synthetic language of aiguide.pretraining, whose entropy rate H is known, and the GPT of
aiguide.inference (2 layers, width 64). Every compressed model is scored by its excess loss over H, so the damage
done by compression is measured against a floor no model can beat. Requires numpy and torch.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------- listings
def quantize(w, bits, per_channel=False):
    """Symmetric quantization; per_channel: one scale per row."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = w.abs().amax(dim=1, keepdim=True)
    else:
        amax = w.abs().max()
    scale = amax.clamp(min=1e-12) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q, scale                  # w is approximately q * scale


def magnitude_masks(weights, sparsity):
    """Global magnitude pruning: keep the largest |w| overall."""
    flat = torch.cat([w.abs().flatten() for w in weights])
    k = int(sparsity * flat.numel())
    if k == 0:
        return [torch.ones_like(w, dtype=torch.bool) for w in weights]
    cut = flat.kthvalue(k).values
    return [w.abs() > cut for w in weights]


def n_m_mask(w, n=2, m=4):
    """Keep the n largest |w| in every group of m along a row."""
    groups = w.abs().reshape(w.shape[0], -1, m)
    keep = groups.topk(n, dim=-1).indices
    mask = torch.zeros_like(groups, dtype=torch.bool)
    mask.scatter_(-1, keep, True)
    return mask.reshape(w.shape)


def distill_loss(s_logits, t_logits, targets, T=2.0, alpha=0.5):
    """Hinton et al.: soft-target KL (times T^2) mixed with CE."""
    soft = F.kl_div(F.log_softmax(s_logits / T, dim=-1),
                    F.log_softmax(t_logits / T, dim=-1),
                    log_target=True, reduction="batchmean")
    hard = F.cross_entropy(s_logits, targets)
    return alpha * T * T * soft + (1 - alpha) * hard


def cache_lookup(q, keys, answers, threshold):
    """Semantic cache: answer of the most similar stored query."""
    if len(keys) == 0:
        return None
    sims = keys @ q                  # unit vectors: cosine
    best = int(np.argmax(sims))
    return answers[best] if sims[best] >= threshold else None


# ---------------------------------------------- helpers (not printed)
def dequantize(q, scale):
    return q * scale


def matrices(model):
    """The weight matrices of the linear layers (the token embedding is tied to the output layer and kept)."""
    return [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear) and m.weight is not model.tok.weight]


def teacher(seed: int = 0):
    """The GPT of the inference chapter and the language it was trained on."""
    from aiguide import inference as inf
    from aiguide import pretraining as pt

    lang = pt.Language()
    model, n = inf.chapter_model(lang)
    return model, n, lang


def test_loss(model, lang) -> float:
    from aiguide import inference as inf
    from aiguide import pretraining as pt

    return pt.evaluate(model, lang.test, T=inf.T_CTX)


def quantization_table(bits=(8, 6, 4, 3)):
    """Excess loss over H after quantizing every linear weight matrix, per tensor and per row."""
    import copy

    model, n, lang = teacher()
    base = test_loss(model, lang)
    out = {"H": lang.H, "fp32": base, "params": n, "matrix_params": sum(w.numel() for w in matrices(model))}
    for b in bits:
        for per_channel in (False, True):
            m = copy.deepcopy(model)
            se, cnt, pred = 0.0, 0, 0.0
            with torch.no_grad():
                for w in matrices(m):
                    q, s = quantize(w, b, per_channel)
                    deq = dequantize(q, s)
                    se += float(((deq - w) ** 2).sum())
                    step = s.expand_as(w) if per_channel else s * torch.ones_like(w)
                    pred += float((step ** 2 / 12).sum())
                    cnt += w.numel()
                    w.copy_(deq)
            out[(b, per_channel)] = {"loss": test_loss(m, lang), "mse": se / cnt, "pred_mse": pred / cnt}
    return out


def outlier_experiment(bits=(8, 4), scale=20.0):
    """One large weight in the first MLP matrix inflates the per-tensor step; per-row scales contain the damage.
    The outlier is kept in full precision after quantization, as LLM.int8() does for outlier dimensions, so the model
    itself is unchanged except for the rounding of the other weights."""
    import copy

    model, _, lang = teacher()
    out = {"fp32": test_loss(model, lang)}
    w0 = model.blocks[0].mlp[0].weight
    with torch.no_grad():
        i = int(w0.abs().argmax())
        r, c = divmod(i, w0.shape[1])
        out["outlier_from"] = w0[r, c].item()
        w0[r, c] = w0[r, c] * scale
    out["fp32_outlier"] = test_loss(model, lang)
    out["outlier_to"] = w0[r, c].item()
    for b in bits:
        for per_channel in (False, True):
            m = copy.deepcopy(model)
            with torch.no_grad():
                w = m.blocks[0].mlp[0].weight
                keep = float(w[r, c])
                q, s = quantize(w, b, per_channel)
                w.copy_(dequantize(q, s))
                w[r, c] = keep
            out[(b, per_channel)] = test_loss(m, lang)
    return out


def _batches(data: np.ndarray, T: int, B: int, steps: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    d = torch.from_numpy(data)
    for _ in range(steps):
        idx = torch.randint(0, len(data) - T - 1, (B,), generator=g)
        yield torch.stack([d[i:i + T + 1] for i in idx])


def finetune_masked(model, masks, data: np.ndarray, lr: float = 1e-4, T: int = 64, B: int = 8, seed: int = 0):
    """Train the pruned model for one pass over data, re-applying the masks after every step."""
    from aiguide import pretraining as pt

    mats = matrices(model)
    steps = (len(data) - 1) // (T * B)
    with pt.one_thread():
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / steps)
        for batch in _batches(data, T, B, steps, seed):
            loss = pt.next_token_loss(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for w, m in zip(mats, masks):
                    w.mul_(m)
        model.eval()
    return model


def pruning_table(sparsities=(0.3, 0.5, 0.7, 0.9), finetune_tokens: int = 2 ** 18):
    """Excess loss over H after global magnitude pruning of the linear weight matrices, before and after fine-tuning,
    and the same for 2:4 structured pruning (50%)."""
    import copy

    model, _, lang = teacher()
    out = {"H": lang.H, "dense": test_loss(model, lang)}
    tune = lang.train[2 ** 21 + 1: 2 ** 21 + 1 + finetune_tokens + 1]       # tokens the teacher has not seen
    for s in sparsities:
        m = copy.deepcopy(model)
        masks = magnitude_masks(matrices(m), s)
        with torch.no_grad():
            for w, k in zip(matrices(m), masks):
                w.mul_(k)
        before = test_loss(m, lang)
        after = test_loss(finetune_masked(m, masks, tune), lang)
        kept = sum(int(k.sum()) for k in masks) / sum(k.numel() for k in masks)
        out[("global", s)] = {"before": before, "after": after, "kept": kept}
    m = copy.deepcopy(model)
    masks = [n_m_mask(w) for w in matrices(m)]
    with torch.no_grad():
        for w, k in zip(matrices(m), masks):
            w.mul_(k)
    before = test_loss(m, lang)
    out[("2:4", 0.5)] = {"before": before, "after": test_loss(finetune_masked(m, masks, tune), lang),
                         "kept": sum(int(k.sum()) for k in masks) / sum(k.numel() for k in masks)}
    # control: fine-tuning the dense model on the same tokens
    out["dense_finetuned"] = test_loss(finetune_masked(copy.deepcopy(model), [torch.ones_like(w, dtype=torch.bool)
                                                                            for w in matrices(model)], tune), lang)
    return out


def train_student(data: np.ndarray, mode: str, d_model: int = 16, T: int = 64, B: int = 8, lr: float = 3e-3,
                  temperature: float = 2.0, alpha: float = 0.5, seed: int = 0, teacher_model=None, P=None,
                  steps: int | None = None):
    """A small GPT trained for one pass over data with hard labels ('hard'), with the teacher's soft targets
    ('teacher', distill_loss) or with the true next-token distribution of the source ('source', KL to the truth)."""
    from aiguide import pretraining as pt
    from aiguide.mini_gpt import GPT, GPTConfig

    with pt.one_thread():
        torch.manual_seed(seed)
        student = GPT(GPTConfig(pt.V, T, 2, max(1, d_model // 16), d_model))
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
        steps = steps or (len(data) - 1) // (T * B)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (1 - s / steps))
        Pt = torch.from_numpy(P).float() if P is not None else None
        for batch in _batches(data, T, B, steps, seed):
            x, y = batch[:, :-1], batch[:, 1:]
            logits, _ = student(x)
            if mode == "hard":
                loss = F.cross_entropy(logits.reshape(-1, pt.V), y.reshape(-1))
            elif mode == "teacher":
                with torch.no_grad():
                    t_logits, _ = teacher_model(x)
                loss = distill_loss(logits.reshape(-1, pt.V), t_logits.reshape(-1, pt.V), y.reshape(-1),
                                    temperature, alpha)
            else:
                target = Pt[x[:, :-1], x[:, 1:]]                       # true distribution of x[t+1] given x[t-1], x[t]
                logp = F.log_softmax(logits[:, 1:], dim=-1)
                loss = -(target * logp).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        student.eval()
    return student, sum(p.numel() for p in student.parameters())


def distillation_table(transfer=(2 ** 14, 2 ** 16), seeds=(0, 1, 2), d_model: int = 32, steps: int = 2000):
    """Test loss of a width-32 student trained for a fixed number of steps on a small transfer set (many epochs), with
    hard labels, with the teacher's soft targets (T = 1, alpha = 1 and T = 2, alpha = 0.5) and with the true source
    distribution; plus hard labels on fresh data (one pass over steps * T * B tokens)."""
    model, n_teacher, lang = teacher()
    out = {"H": lang.H, "teacher": test_loss(model, lang), "teacher_params": n_teacher, "steps": steps}
    start = 2 ** 21 + 1
    variants = {"hard": ("hard", {}), "kd_t1": ("teacher", dict(temperature=1.0, alpha=1.0)),
                "kd_t2": ("teacher", dict(temperature=2.0, alpha=0.5)), "source": ("source", {})}
    for N in transfer:
        data = lang.train[start: start + N + 1]
        for name, (mode, kw) in variants.items():
            out[(N, name)] = [test_loss(train_student(data, mode, d_model=d_model, seed=sd, teacher_model=model,
                                                      P=lang.P, steps=steps, **kw)[0], lang) for sd in seeds]
    fresh_n = steps * 64 * 8
    fresh = lang.train[start: start + fresh_n + 1]
    res = [train_student(fresh, "hard", d_model=d_model, seed=sd, steps=steps) for sd in seeds]
    out[(fresh_n, "hard")] = [test_loss(st, lang) for st, _ in res]
    out["student_params"] = res[0][1]
    return out


# ---------------------------------------------- compilation: fusion of element-wise operations
GELU_C = math.sqrt(2 / math.pi)


def gelu_unfused(x):
    """tanh-GELU as eight separate element-wise operations, each reading and writing whole tensors."""
    a = x * x
    b = a * x
    c = b * 0.044715
    d = x + c
    e = d * GELU_C
    f = torch.tanh(e)
    g = f + 1.0
    h = x * g
    return h * 0.5


GELU_OPS = [  # (name, tensors read) for the unfused version; every op writes one tensor
    ("x*x", 1), ("a*x", 2), ("b*c0", 1), ("x+c", 2), ("d*c1", 1), ("tanh", 1), ("f+1", 1), ("x*g", 2), ("h*0.5", 1)]


def fusion_bytes(n: int, bytes_per: int = 4) -> dict:
    """Memory traffic of the unfused and the fused tanh-GELU over n elements, counting each tensor read or written once."""
    unfused = sum(reads + 1 for _, reads in GELU_OPS) * n * bytes_per
    fused = 2 * n * bytes_per                       # read x once, write the result once
    return {"ops": len(GELU_OPS), "unfused": unfused, "fused": fused, "ratio": unfused / fused}


def _chain8(t):
    for _ in range(8):
        t = t * 1.0001
    return t


def fusion_timing(n: int = 2 ** 24, reps: int = 7) -> dict:
    """Wall-clock nanoseconds per element (one thread, best of reps) of the unfused GELU, PyTorch's fused GELU kernel,
    tanh alone, one multiplication pass and eight multiplication passes; machine dependent."""
    from aiguide import pretraining as pt

    with pt.one_thread():
        x = torch.randn(n, generator=torch.Generator().manual_seed(0))
        ref = F.gelu(x, approximate="tanh")
        err = float((gelu_unfused(x) - ref).abs().max())
        fns = {"unfused": gelu_unfused, "fused": lambda t: F.gelu(t, approximate="tanh"), "tanh": torch.tanh,
               "mul": lambda t: t * 1.0001, "mul8": _chain8}
        ns = {}
        for name, fn in fns.items():
            fn(x)
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                fn(x)
                best = min(best, time.perf_counter() - t0)
            ns[name] = best / n * 1e9
    return {"max_abs_diff": err, **ns, "speedup": ns["unfused"] / ns["fused"], "mul8_ratio": ns["mul8"] / ns["mul"]}


# ---------------------------------------------- inference cost on the hypothetical GPU G of the inference chapter
GPU_G = {"flops": 300e12, "bandwidth": 2e12, "memory": 80e9}


def decode_ms(n_params: float, bytes_per_param: float, batch: int = 1) -> float:
    """Roofline time of one decode step (weights only, no KV cache) on GPU G, in milliseconds."""
    from aiguide import inference as inf

    return 1e3 * inf.decode_step_seconds(n_params, batch, 0, GPU_G["flops"], GPU_G["bandwidth"], bytes_per_param)


def prefill_seconds(n_params: float, tokens: int) -> float:
    """Compute-bound prefill time on GPU G: 2 N FLOPs per token."""
    return 2 * n_params * tokens / GPU_G["flops"]


def prompt_cost(prefix: int, suffix: int, output: int, p_in: float, p_out: float, cached_discount: float,
                cached: bool) -> float:
    """Cost of one request; with a cached prefix the prefix tokens are billed at p_in * cached_discount."""
    prefix_price = p_in * cached_discount if cached else p_in
    return prefix * prefix_price + suffix * p_in + output * p_out


# ---------------------------------------------- semantic cache with a known answer for every query
def cache_world(n_intents: int = 400, templates: int = 20, dim: int = 64, pairs: int = 60, pair_cos: float = 0.9,
                template_noise: float = 0.35, zipf: float = 1.1, seed: int = 0):
    """Intents with unit-vector centres; the first 2*pairs intents come in confusable pairs whose centres have cosine
    pair_cos but whose answers differ. A query is (intent, template); its embedding is the normalised centre plus a fixed
    noise vector per (intent, template), so an exact repeat has cosine 1 with itself. Intent popularity is Zipf."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_intents, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    for i in range(pairs):
        a, b = 2 * i, 2 * i + 1
        u = centres[b] - (centres[b] @ centres[a]) * centres[a]
        u /= np.linalg.norm(u)
        centres[b] = pair_cos * centres[a] + math.sqrt(1 - pair_cos ** 2) * u
    noise = rng.standard_normal((n_intents, templates, dim)) * template_noise / math.sqrt(dim)
    emb = centres[:, None, :] + noise
    emb /= np.linalg.norm(emb, axis=2, keepdims=True)
    w = 1 / np.arange(1, n_intents + 1) ** zipf
    popularity = rng.permutation(w / w.sum())
    return {"emb": emb, "p": popularity, "templates": templates, "pairs": pairs}


def run_cache(world: dict, threshold: float, n_queries: int = 20000, seed: int = 1) -> dict:
    """Stream queries through a semantic cache that stores every miss. Returns hit rate and wrong-answer rate."""
    rng = np.random.default_rng(seed)
    n_int, K, _ = world["emb"].shape
    intents = rng.choice(n_int, n_queries, p=world["p"])
    temps = rng.integers(0, K, n_queries)
    keys, answers = [], []
    hits = wrong = wrong_paired = 0
    store = np.empty((0, world["emb"].shape[2]))
    for i, k in zip(intents, temps):
        q = world["emb"][i, k]
        got = cache_lookup(q, store, answers, threshold)
        if got is None:
            store = np.vstack([store, q])
            answers.append(int(i))
        else:
            hits += 1
            wrong += int(got != i)
            wrong_paired += int(got != i and i < 2 * world["pairs"] and got // 2 == i // 2)
    return {"hit": hits / n_queries, "wrong": wrong / n_queries, "stored": len(answers), "wrong_paired": wrong_paired}


def exact_hit_rate(world: dict, n_queries: int = 20000) -> float:
    """Expected hit rate of an exact-match cache: 1 - E[distinct (intent, template)] / n, in closed form."""
    p = np.repeat(world["p"] / world["templates"], world["templates"])
    distinct = np.sum(1 - (1 - p) ** n_queries)
    return float(1 - distinct / n_queries)


def intent_hit_bound(world: dict, n_queries: int = 20000) -> float:
    """Hit rate of a perfect intent-level cache (every repeat of an intent hits): 1 - E[distinct intents] / n."""
    distinct = np.sum(1 - (1 - world["p"]) ** n_queries)
    return float(1 - distinct / n_queries)


def cache_table(thresholds=(0.95, 0.9, 0.85, 0.8, 0.75), seeds=(1, 2, 3)) -> dict:
    """Mean hit rate, wrong-answer rate and stored entries over seeds, for exact match and each cosine threshold."""
    w = cache_world()
    out = {"exact_closed": exact_hit_rate(w), "intent_bound": intent_hit_bound(w)}
    for th in (1.0 - 1e-9,) + tuple(thresholds):
        runs = [run_cache(w, th, seed=sd) for sd in seeds]
        key = "exact" if th > 0.999 else th
        out[key] = {k: float(np.mean([r[k] for r in runs])) for k in ("hit", "wrong", "stored", "wrong_paired")}
    return out


def cache_cost(row: dict, c_call: float, c_wrong: float) -> float:
    """Expected cost per query: an LLM call for every miss plus a penalty for every wrong cached answer."""
    return (1 - row["hit"]) * c_call + row["wrong"] * c_wrong


def weight_bytes(n_params: float, bits: int, group: int | None = None, scale_bytes: int = 2) -> float:
    """Bytes to store the weights at the given bit width, plus one scale per group of weights if group is set."""
    per = bits / 8 + (scale_bytes / group if group else 0.0)
    return n_params * per


def csr_bytes_per_weight(density: float, value_bytes: int = 2, index_bytes: int = 4) -> float:
    """Average bytes per original weight when only the non-zeros are stored with a column index each."""
    return density * (value_bytes + index_bytes)


def cache_world_cosines(world: dict | None = None) -> dict:
    """Mean cosine between two phrasings of the same intent, and between phrasings of two paired intents."""
    world = world or cache_world()
    e = world["emb"]
    K = e.shape[1]
    iu = np.triu_indices(K, 1)
    same = np.einsum("ikd,ild->ikl", e, e)[:, iu[0], iu[1]]
    pair = np.stack([e[2 * i] @ e[2 * i + 1].T for i in range(world["pairs"])])
    return {"same_intent": float(same.mean()), "paired": float(pair.mean()), "same_min": float(same.min()),
            "paired_max": float(pair.max())}
