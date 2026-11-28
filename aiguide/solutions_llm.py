"""Worked answers to the [C] exercises of the part "Transformers and Large Language Models" (Appendix E).

Each function reproduces one exercise and returns every intermediate printed in book/appendices/solutions/llm.
Where an exercise names a chapter function, that function is called here. Pure standard library except
llm_pretraining_c3 (aiguide.pretraining imports numpy and torch) and llm_inference_c2 (aiguide.inference likewise).
"""
import math

from aiguide import attention as att
from aiguide import multimodal as mm
from aiguide import nlp
from aiguide import post_training as post
from aiguide import prompting as pr
from aiguide.numerics import softmax


# ---------------------------------------------- Foundations of NLP
TFIDF_DOCS = ["tôi thấy mạng chậm vào buổi tối", "tôi thấy hóa đơn tôi cao", "mạng của tôi mất từ tối qua"]
TFIDF_QUERY = "mạng chậm buổi tối"


def nlp_c1() -> dict:
    """cos(q, d1) with TF-IDF; the query is weighted with the idf of the three documents (as in the chapter)."""
    docs = [d.split() for d in TFIDF_DOCS]
    vecs, idf = nlp.tfidf(docs)
    q = {t: c * idf[t] for t, c in _counts(TFIDF_QUERY.split()).items()}
    d1 = vecs[0]
    dot = sum(x * d1.get(t, 0.0) for t, x in q.items())
    nq = math.sqrt(sum(x * x for x in q.values()))
    nd1 = math.sqrt(sum(x * x for x in d1.values()))
    return {"idf2": math.log(3 / 2), "idf1": math.log(3), "dot": dot, "norm_q": nq, "norm_d1": nd1,
            "cos": nlp.cosine(q, d1), "cos_manual": dot / (nq * nd1)}


def _counts(toks):
    out = {}
    for t in toks:
        out[t] = out.get(t, 0) + 1
    return out


def nlp_c2() -> dict:
    vocab = nlp.char_vocab({"ngân": 4, "hàng": 3, "ngang": 2})
    first = nlp.pair_counts(vocab)
    merges = nlp.train_bpe(vocab, 2)
    after1 = nlp.pair_counts(nlp.merge(vocab, merges[0]))
    final = nlp.merge(nlp.merge(vocab, merges[0]), merges[1])
    hang = nlp.encode_word(tuple(nlp.nfc("hang")) + ("_",), merges)
    return {"first": first, "after1": after1, "merges": merges, "final": final, "hang": hang}


BIGRAM_TRAIN = [["tôi", "muốn", "hủy"], ["tôi", "muốn", "đổi", "gói"], ["anh", "muốn", "hủy", "gói"]]


def nlp_c3() -> dict:
    sent = [["tôi", "muốn", "đổi", "gói"]]
    out = {}
    for k in (0.0, 1.0):
        prob = nlp.bigram_model(BIGRAM_TRAIN, k=k)
        toks = ["<s>"] + sent[0] + ["</s>"]
        ps = [prob(a, b) for a, b in zip(toks, toks[1:])]
        out[k] = {"probs": ps, "product": math.prod(ps), "ppl": nlp.perplexity(sent, prob)}
    return out


# ---------------------------------------------- The Transformer architecture
def transformer_c1() -> dict:
    Q = K = [[1.0, 0.0], [0.0, 1.0]]
    V = [[2.0, 0.0], [0.0, 4.0]]
    s, A, O = att.attention(Q, K, V)
    _, Ac, Oc = att.attention(Q, K, V, causal=True)
    return {"scores": s, "A": A, "AV": O, "A_causal": Ac, "AV_causal": Oc}


def transformer_c2() -> dict:
    V, ctx, d, L = 50257, 1024, 1024, 24
    block = 12 * d * d + 13 * d
    total = att.gpt_param_count(V, ctx, d, L)
    return {"Vd": V * d, "pos": ctx * d, "block": block, "blocks": L * block, "ln": 2 * d, "total": total,
            "block_share": L * block / total}


# ---------------------------------------------- Pretraining LLMs
def pretraining_c1() -> dict:
    p, q = (0.5, 0.3, 0.2), (0.6, 0.2, 0.2)
    h_pq = -sum(a * math.log(b) for a, b in zip(p, q))
    h_p = -sum(a * math.log(a) for a in p)
    kl = sum(a * math.log(a / b) for a, b in zip(p, q))
    return {"H_pq": h_pq, "H_p": h_p, "KL": kl, "terms_kl": [a * math.log(a / b) for a, b in zip(p, q)]}


def pretraining_c2() -> dict:
    from aiguide import pretraining as pt
    C = pt.training_flops(7e9, 2e12)
    gpu_seconds = C / 4e14
    return {"flops": C, "gpu_seconds": gpu_seconds, "gpu_hours": gpu_seconds / 3600}


CHINCHILLA = {"A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}


def pretraining_c3() -> dict:
    from aiguide import pretraining as pt
    out = {}
    for C in (1e21, 1e23):
        N, D = pt.compute_optimal(C, **CHINCHILLA)
        out[C] = {"N": N, "D": D, "ratio": D / N}
    a, b = CHINCHILLA["alpha"], CHINCHILLA["beta"]
    out["exponent"] = (a - b) / (a + b)
    out["growth"] = out[1e23]["ratio"] / out[1e21]["ratio"]
    return out


# ---------------------------------------------- Inference and decoding
def inference_c1() -> dict:
    z = [3.0, 1.0, 0.0, 0.0]
    q1 = softmax(z)
    q2 = softmax([x / 2 for x in z])
    out = {"exp1": [math.exp(x) for x in z], "sum1": sum(math.exp(x) for x in z), "q1": q1,
           "exp2": [math.exp(x / 2) for x in z], "sum2": sum(math.exp(x / 2) for x in z), "q2": q2}
    for p in (0.8, 0.95):
        order = sorted(range(4), key=lambda i: -q1[i])
        kept, mass = [], 0.0
        for i in order:              # the smallest prefix whose mass reaches p
            if mass >= p:
                break
            kept.append(i)
            mass += q1[i]
        out[p] = {"kept": kept, "mass": mass, "renorm": [q1[i] / mass for i in kept]}
    return out


def inference_c2() -> dict:
    from aiguide import inference as inf
    L, h, d = 40, 40, 5120
    dh = d // h
    out = {"d_head": dh}
    for hkv in (40, 8):
        tok = inf.kv_cache_bytes(L, hkv, dh, 1)
        seq = inf.kv_cache_bytes(L, hkv, dh, 4096)
        out[hkv] = {"token": tok, "seq": seq, "seq_gib": seq / 2 ** 30, "fit": int((80e9 - 26e9) // seq),
                    "fit_exact": (80e9 - 26e9) / seq}
    return out


def inference_c3() -> dict:
    alpha, c = 0.6, 0.1
    out = {}
    for g in (1, 3, 6):
        e = (1 - alpha ** (g + 1)) / (1 - alpha)
        out[g] = {"pow": alpha ** (g + 1), "tokens": e, "cost": g * c + 1, "speedup": e / (g * c + 1)}
    return out


# ---------------------------------------------- Post-training
def post_c1() -> dict:
    diff = 2 - 0.5
    p = 1 / (1 + math.exp(-diff))
    p10 = 1 / (1 + math.exp(-((2 + 10) - (0.5 + 10))))
    return {"diff": diff, "exp": math.exp(-diff), "p": p, "loss_y2": -math.log(1 - p), "p_shift": p10}


def post_c2() -> dict:
    p = 0.01
    k_needed = math.ceil(math.log(0.1) / math.log(1 - p))
    return {k: post.pass_at_k(p, k) for k in (1, 10, 100)} | {
        "k_real": math.log(0.1) / math.log(1 - p), "k": k_needed, "at_k": post.pass_at_k(p, k_needed),
        "at_k_minus": post.pass_at_k(p, k_needed - 1)}


def post_c3() -> dict:
    full, lora = post.lora_params(4096, 11008, 16)
    return {"full": full, "lora": lora, "ratio": full / lora, "share": lora / full}


# ---------------------------------------------- Prompting and context
def prompt_c1() -> dict:
    p, cf = [0.5, 0.3, 0.2], [0.6, 0.3, 0.1]
    w = [a / b for a, b in zip(p, cf)]
    cal = pr.contextual_calibration(p, cf)
    return {"w": w, "sum": sum(w), "cal": cal, "before": p.index(max(p)), "after": cal.index(max(cal))}


def prompt_c2() -> dict:
    window, out, system, turn, chunk, turns = 32768, 2048, 1500, 180, 350, 20
    left = window - out - system - turns * turn
    n = left // chunk
    inp = system + turns * turn + n * chunk
    return {"history": turns * turn, "left": left, "chunks": n, "input": inp,
            "cost": inp * 3 / 1e6, "cost_window": (window - out) * 3 / 1e6}


def prompt_c3() -> dict:
    m3 = pr.majority_vote_accuracy(0.7, 3)
    m7 = pr.majority_vote_accuracy(0.7, 7)
    m7_low = pr.majority_vote_accuracy(0.3, 7)
    return {"m3": m3, "m7": m7, "m7_low": m7_low, "single": 0.6 * 0.7 + 0.4 * 0.3,
            "major": 0.6 * m7 + 0.4 * m7_low}


# ---------------------------------------------- Multimodal
CLIP_S = [[0.9, 0.3, 0.1], [0.2, 0.8, 0.5], [0.4, 0.6, 0.7]]


def _symmetric_loss(S, tau):
    n = len(S)
    rows = [math.log(sum(math.exp((S[i][j] - S[i][i]) / tau) for j in range(n))) for i in range(n)]
    cols = [math.log(sum(math.exp((S[i][j] - S[j][j]) / tau) for i in range(n))) for j in range(n)]
    return rows, cols, (sum(rows) / n + sum(cols) / n) / 2


def multimodal_c1() -> dict:
    rows, cols, loss = _symmetric_loss(CLIP_S, 1.0)
    r01, c01, loss01 = _symmetric_loss(CLIP_S, 0.1)
    return {"rows": rows, "cols": cols, "row_mean": sum(rows) / 3, "col_mean": sum(cols) / 3, "loss": loss,
            "row_mean_01": sum(r01) / 3, "col_mean_01": sum(c01) / 3, "loss_01": loss01}


def multimodal_c2() -> dict:
    a = mm.visual_tokens(336, 336)
    b = mm.visual_tokens(2352, 1680, tile=336)
    c = 64
    return {"a": a, "b": b, "c": c, "tiles": math.ceil(2352 / 336) * math.ceil(1680 / 336),
            "native": mm.visual_tokens(2352, 1680), "kv_b": b * mm.KV_BYTES_PER_TOKEN,
            "kv_b_mb": b * mm.KV_BYTES_PER_TOKEN / 1e6}


WER_REF = "giao hàng trước ngày mười lăm tháng ba"
WER_HYP = "giao hang truoc ngay 15 thang 3"
NUMBER_WORDS = {"mười lăm": "15", "ba": "3"}


def normalize_numbers(s: str) -> str:
    """Spelled-out numbers of this exercise to digits (whole words only), then tone marks removed."""
    words = s.split()
    out, i = [], 0
    while i < len(words):
        two = " ".join(words[i:i + 2])
        if two in NUMBER_WORDS:
            out.append(NUMBER_WORDS[two])
            i += 2
        elif words[i] in NUMBER_WORDS:
            out.append(NUMBER_WORDS[words[i]])
            i += 1
        else:
            out.append(words[i])
            i += 1
    return mm.strip_tones(" ".join(out))


def multimodal_c3() -> dict:
    ref_n, hyp_n = normalize_numbers(WER_REF), normalize_numbers(WER_HYP)
    return {"ref_words": len(WER_REF.split()), "ref_chars": len(WER_REF),
            "word_edits": mm.edit_distance(WER_REF.split(), WER_HYP.split()), "char_edits": mm.edit_distance(WER_REF, WER_HYP),
            "wer": mm.wer(WER_REF, WER_HYP), "cer": mm.cer(WER_REF, WER_HYP),
            "ref_norm": ref_n, "hyp_norm": hyp_n, "wer_norm": mm.wer(ref_n, hyp_n), "cer_norm": mm.cer(ref_n, hyp_n),
            "tones_only_wer": mm.wer(mm.strip_tones(WER_REF), mm.strip_tones(WER_HYP))}


# ============================================== [N] exercises
# ---------------------------------------------- listing of multimodal:n3 (keep these lines first)
def edit_ops(ref, hyp):
    """Edit distance with its split into substitutions S,
    deletions D and insertions I; one row of (cost, S, D, I)."""
    row = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        prev, row[0] = row[0], (i, 0, i, 0)
        for j in range(1, len(hyp) + 1):
            c, s, d, n = prev
            sub = (c + 1, s + 1, d, n) if ref[i - 1] != hyp[j - 1] \
                else prev
            c, s, d, n = row[j]
            dele = (c + 1, s, d + 1, n)
            c, s, d, n = row[j - 1]
            ins = (c + 1, s, d, n + 1)
            prev, row[j] = row[j], min(sub, dele, ins)
    return row[-1][1:]


# ---------------------------------------------- nlp-foundations:n1, n2
def uniform_perplexity_check(seed: int = 0, n: int = 200) -> dict:
    """The chapter's Markov source (12 words and </s>): a uniform model has perplexity |V| = 13 on any sample; the
    floor e^H of the source; and the per-token log-loss of a few models, which is never below H in expectation."""
    import numpy as np
    rows = nlp.markov_source()
    vocab = list(rows["<s>"])
    sents = nlp.sample_sentences(rows, n, seed)
    uni = nlp.perplexity(sents, lambda a, b: 1 / len(vocab))
    h = nlp.entropy_rate(rows)
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(5):                                    # random wrong models q: exact expected loss minus H
        q = {a: dict(zip(vocab, rng.dirichlet(np.ones(len(vocab))))) for a in rows}
        states = list(rows)
        P = np.array([[rows[a].get(b, 0.0) if b != "<s>" else 0.0 for b in states] for a in states])
        visits = np.linalg.solve(np.eye(len(states)) - P.T, np.eye(len(states))[0])
        cross = np.array([-sum(rows[a][b] * math.log(q[a][b]) for b in vocab) for a in states])
        gaps.append(float(visits @ cross / visits.sum()) - h)
    return {"V": len(vocab), "uniform_ppl": uni, "H": h, "floor": math.exp(h), "gaps": gaps}


def bpe_merge_check(trials: int = 300, merges: int = 8, seed: int = 0) -> dict:
    """Random small corpora and the chapter's merge rule. Checks: every merge lowers the weighted symbol count by
    the weighted number of replaced occurrences, which is at least 1; the total drop after M merges is at least M;
    no adjacent occurrence of a merged pair is left; no merge rule repeats; and every merge creates a string not
    yet in the vocabulary, so the vocabulary has exactly |V0| + M symbols (the assumption of the solution)."""
    import random
    rng = random.Random(seed)
    ok = dict(drop=True, total=True, gone=True, distinct=True, new_string=True)
    for _ in range(trials):
        words = {"".join(rng.choice("abc") for _ in range(rng.randint(2, 8))): rng.randint(1, 4)
                 for _ in range(rng.randint(1, 5))}
        v = nlp.char_vocab(words)
        vocab = {sym for w in v for sym in w}
        start = sum(len(w) * c for w, c in v.items())
        rules = []
        for _ in range(merges):
            pairs = nlp.pair_counts(v)
            if not pairs:
                break
            best = min(pairs, key=lambda p: (-pairs[p], p))
            before = sum(len(w) * c for w, c in v.items())
            v = nlp.merge(v, best)
            after = sum(len(w) * c for w, c in v.items())
            replaced = sum(c * sum(1 for x in w if x == best[0] + best[1]) for w, c in v.items())
            ok["drop"] &= before - after == replaced >= 1      # exact when the new string was not there yet
            ok["gone"] &= nlp.pair_counts(v)[best] == 0
            ok["distinct"] &= best not in rules
            ok["new_string"] &= best[0] + best[1] not in vocab
            vocab.add(best[0] + best[1])
            rules.append(best)
        end = sum(len(w) * c for w, c in v.items())
        ok["total"] &= start - end >= len(rules) and len(vocab) == len(set(x for w in words
                                                                             for x in w + "_")) + len(rules)
    return ok


# ---------------------------------------------- transformer:n1, n2
def rope_matrix(m: int, d: int = 8, base: float = 10000.0):
    import numpy as np
    R = np.zeros((d, d))
    for i in range(d // 2):
        a = m * base ** (-2 * i / d)
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return R


def two_digit_addition(seed: int = 0, steps: int = 4000, eval_every: int = 1000, held_a: int = 7,
                       n_random: int = 100, batch: int = 64, lr: float = 3e-3) -> list:
    """The chapter's GPT (2 blocks, 2 heads, d = 48) on a+b with a, b in 0..99. Held out: every problem with a = held_a
    (100 problems, the rule split) and 100 random other problems (the random split); 9800 train. The loss counts only
    the answer digits and the closing newline. Accuracy = greedy answer exactly right, computed with teacher forcing
    (greedy decoding is right iff the argmax is right at every answer position given the right prefix)."""
    import random
    import torch
    import torch.nn.functional as F
    from aiguide.addition_gpt import STOI, VOCAB, encode
    from aiguide.mini_gpt import GPT, GPTConfig
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        problems = [(a, b) for a in range(100) for b in range(100)]
        rule = [p for p in problems if p[0] == held_a]
        rest = [p for p in problems if p[0] != held_a]
        random.Random(seed).shuffle(rest)
        rand_held, train = rest[:n_random], rest[n_random:]

        def lines(ps):
            xs, ys = [], []
            for a, b in ps:
                s = encode(f"\n{a}+{b}={a + b}\n")
                k = s.index(STOI["="])
                x, y = s[:-1], [t if i >= k else -100 for i, t in enumerate(s[1:])]
                xs.append(x + [0] * (12 - len(x)))
                ys.append(y + [-100] * (12 - len(y)))
            return torch.tensor(xs), torch.tensor(ys)

        model = GPT(GPTConfig(vocab_size=len(VOCAB), block_size=16))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        carry = lambda ps, c: [p for p in ps if (p[0] % 10 + p[1] % 10 >= 10) == c]
        sets = {"train": lines(train), "random": lines(rand_held), "rule": lines(rule),
                "train_carry": lines(carry(train, True)), "train_nocarry": lines(carry(train, False)),
                "rule_carry": lines(carry(rule, True)), "rule_nocarry": lines(carry(rule, False))}
        Xtr, Ytr = sets["train"]

        def acc(X, Y):
            model.eval()
            with torch.no_grad():
                pred = model(X)[0].argmax(-1)
            model.train()
            return ((pred == Y) | (Y == -100)).all(1).float().mean().item()

        hist = []
        for step in range(steps + 1):
            if step % eval_every == 0:
                hist.append((step, {k: acc(*v) for k, v in sets.items()}))
            if step == steps:
                break
            idx = torch.randint(0, len(Xtr), (batch,), generator=gen)
            logits, _ = model(Xtr[idx])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), Ytr[idx].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return hist
    finally:
        torch.set_num_threads(old)


# ---------------------------------------------- llm-pretraining:n1, n2
CHINCHILLA = dict(A=406.4, B=410.7, alpha=0.34, beta=0.28)


def scaling_ratio(C: float = 5.88e23) -> dict:
    from aiguide.pretraining import compute_optimal
    N, D = compute_optimal(C, **CHINCHILLA)
    model_part = CHINCHILLA["A"] / N ** CHINCHILLA["alpha"]
    data_part = CHINCHILLA["B"] / D ** CHINCHILLA["beta"]
    return {"ratio": model_part / data_part, "beta_over_alpha": CHINCHILLA["beta"] / CHINCHILLA["alpha"],
            "model_part": model_part, "data_part": data_part, "N": N, "D": D}


def minhash_exact(A=(1, 2, 3, 4), B=(2, 3, 4, 5)) -> dict:
    """Over all permutations h of the union: P[min h(A) = min h(B)] and the variance of the m-hash estimator."""
    from fractions import Fraction
    from itertools import permutations
    U = sorted(set(A) | set(B))
    hits = total = 0
    for perm in permutations(range(len(U))):
        h = dict(zip(U, perm))
        hits += min(h[x] for x in A) == min(h[x] for x in B)
        total += 1
    J = Fraction(len(set(A) & set(B)), len(U))
    return {"prob": Fraction(hits, total), "J": J, "var4": J * (1 - J) / 4, "se4": math.sqrt(J * (1 - J) / 4)}


def minhash_variance_mc(m: int = 4, reps: int = 20000, seed: int = 0) -> float:
    import numpy as np
    rng = np.random.default_rng(seed)
    A, B, U = {1, 2, 3, 4}, {2, 3, 4, 5}, [1, 2, 3, 4, 5]
    est = []
    for _ in range(reps):
        hits = 0
        for _ in range(m):
            h = dict(zip(U, rng.permutation(5)))
            hits += min(h[x] for x in A) == min(h[x] for x in B)
        est.append(hits / m)
    return float(np.var(est))


# ---------------------------------------------- llm-inference:n1, n2
def spec_round_dist(p_fn, q_fn, ctx: tuple, gamma: int) -> dict:
    """Exact distribution of the output of one round of the chapter's speculative_round."""
    import itertools
    import numpy as np
    V = len(p_fn(ctx))
    out = {}
    for drafts in itertools.product(range(V), repeat=gamma):
        pr, c = 1.0, ctx
        qs, ps = [], []
        for x in drafts:
            q = q_fn(c)
            pr *= q[x]
            qs.append(q)
            c = c + (x,)
        if pr == 0:
            continue
        ps = [p_fn(ctx + drafts[:i]) for i in range(gamma + 1)]
        reach = pr
        for i, x in enumerate(drafts):
            a = min(1.0, ps[i][x] / qs[i][x])
            rej = reach * (1 - a)
            if rej > 0:
                r = np.maximum(ps[i] - qs[i], 0.0)
                for y in range(V):
                    if r[y] > 0:
                        key = drafts[:i] + (y,)
                        out[key] = out.get(key, 0.0) + rej * r[y] / r.sum()
            reach *= a
        for y in range(V):
            key = drafts + (y,)
            out[key] = out.get(key, 0.0) + reach * ps[gamma][y]
    return out


def spec_stream_dist(p_fn, q_fn, ctx: tuple, gamma: int, n: int) -> dict:
    """Exact law of the first n tokens produced by repeated rounds."""
    if n <= 0:
        return {(): 1.0}
    res = {}
    for out, pr in spec_round_dist(p_fn, q_fn, ctx, gamma).items():
        if len(out) >= n:
            res[out[:n]] = res.get(out[:n], 0.0) + pr
        else:
            for rest, pr2 in spec_stream_dist(p_fn, q_fn, ctx + out, gamma, n - len(out)).items():
                res[out + rest] = res.get(out + rest, 0.0) + pr * pr2
    return res


def constrained_samplers(p0, P, delta, finals, n: int) -> dict:
    """Markov model (p0, P) and a DFA (delta[s][y], start 0, accepting finals), sequences of length n. Returns the
    exact conditional law, the law of the sampler R of the chapter (backward recursion for P(rest valid) on the
    product of the two machines), the law of the masked sampler Q, and whether P(rest valid) is constant over the
    allowed tokens of positive model probability at every step reached by R. "Allowed" is the grammar's notion,
    independent of the model: the DFA can still reach an accepting state in exactly the remaining steps."""
    import itertools
    V, S = len(p0), len(delta)
    live = {n: [s in finals for s in range(S)]}
    for t in range(n - 1, -1, -1):
        live[t] = [any(live[t + 1][delta[s][y]] for y in range(V)) for s in range(S)]
    beta = {n: [[1.0 if s in finals else 0.0 for s in range(S)] for _ in range(V)]}
    for t in range(n - 1, 0, -1):
        beta[t] = [[sum(P[x][y] * beta[t + 1][y][delta[s][y]] for y in range(V)) for s in range(S)]
                   for x in range(V)]
    joint, R, Q = {}, {}, {}
    constant = True
    for xs in itertools.product(range(V), repeat=n):
        pr, s, prev = 1.0, 0, None
        r_pr = q_pr = 1.0
        for t, x in enumerate(xs, start=1):
            row = p0 if prev is None else P[prev]
            b = [beta[t][y][delta[s][y]] for y in range(V)]
            allowed = [y for y in range(V) if live[t][delta[s][y]]]
            w = [row[y] * b[y] for y in range(V)]
            if r_pr > 0 and len({round(b[y], 12) for y in allowed if row[y] > 0}) > 1:
                constant = False
            r_pr *= w[x] / sum(w) if sum(w) > 0 else 0.0
            zq = sum(row[y] for y in allowed)
            q_pr *= (row[x] / zq if x in allowed else 0.0) if zq > 0 else 0.0
            pr *= row[x]
            s, prev = delta[s][x], x
        joint[xs] = pr if s in finals else 0.0
        R[xs], Q[xs] = r_pr, q_pr
    total = sum(joint.values())
    cond = {k: v / total for k, v in joint.items()} if total > 0 else None
    return {"cond": cond, "R": R, "Q": Q, "constant": constant, "PL": total}


# ---------------------------------------------- post-training:n1
def dpo_identity(seed: int = 0, n: int = 6, beta: float = 0.5) -> dict:
    """Two prompts with random pi_ref and r: r recovered from pi* up to beta log Z(x); within a prompt the BT probability
    in pi* equals the one in r; across prompts the log Z terms do not cancel."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {}
    for x in (0, 1):
        ref = rng.dirichlet(np.ones(n))
        r = rng.normal(size=n)
        Z = float(np.sum(ref * np.exp(r / beta)))
        star = ref * np.exp(r / beta) / Z
        out[x] = {"ref": ref, "r": r, "Z": Z, "star": star,
                  "recovered": beta * np.log(star / ref) + beta * math.log(Z)}
    return out


# ---------------------------------------------- prompt-context:n1, n2
def majority_bounds(p: float = 0.7, ms=(7, 21, 59)) -> dict:
    out = {m: {"exact": 1 - pr.majority_vote_accuracy(p, m), "hoeffding": math.exp(-2 * m * (p - 0.5) ** 2),
               "chernoff": (2 * math.sqrt(p * (1 - p))) ** m} for m in ms}
    out["m_needed"] = math.log(100) / (2 * (p - 0.5) ** 2)
    out["m_hoeffding"] = next(m for m in range(1, 1000, 2) if math.exp(-2 * m * (p - 0.5) ** 2) <= 0.01)
    out["m_exact"] = next(m for m in range(1, 1000, 2) if 1 - pr.majority_vote_accuracy(p, m) <= 0.01)
    return out


DENSITY_TRAP = [{"tokens": 100, "score": 0.3}, {"tokens": 450, "score": 0.9}, {"tokens": 450, "score": 0.8}]


def density_trap(budget: int = 500) -> dict:
    g = pr.pack_context(DENSITY_TRAP, budget)
    o = pr.pack_optimal(DENSITY_TRAP, budget)
    val = lambda ids: sum(DENSITY_TRAP[i]["score"] for i in ids)
    return {"greedy": g, "greedy_value": val(g), "density": [c["score"] / c["tokens"] for c in DENSITY_TRAP],
            "opt_value": o[0] if isinstance(o, tuple) else val(o), "opt": o}


def fractional_greedy(scores, lengths, budget):
    """Fractional knapsack by density: whole chunks in density order, then a fraction of the first that does not fit."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i] / lengths[i])
    x, left = [0.0] * len(scores), budget
    for i in order:
        x[i] = min(1.0, left / lengths[i])
        left -= x[i] * lengths[i]
        if left <= 0:
            break
    return x


# ---------------------------------------------- multimodal:n1, n2
def clip_grad_check(seed: int = 0, n: int = 5, tau: float = 0.07) -> dict:
    import torch
    g = torch.Generator().manual_seed(seed)
    s = (torch.rand(n, n, generator=g, dtype=torch.float64) * 2 - 1).requires_grad_()
    logits = s / tau
    labels = torch.arange(n)
    loss = (torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels)) / 2
    loss.backward()
    p = torch.softmax(logits, 1)
    q = torch.softmax(logits, 0)
    formula = (p + q - 2 * torch.eye(n, dtype=torch.float64)) / (2 * n * tau)
    return {"autograd": s.grad.detach(), "formula": formula.detach()}


def tilted_two_gaussians(ws=(0, 1, 4), mu: float = 1.0) -> dict:
    """Classes N(+mu, 1) and N(-mu, 1), equal priors, condition c = +. Tilted density p(x|c) p(c|x)^w by quadrature:
    its mean, the mean classifier probability p(c|x) and the mean marginal density p(x) under it."""
    import numpy as np
    x = np.linspace(-12, 14, 260001)
    dx = x[1] - x[0]
    N = lambda x, m: np.exp(-(x - m) ** 2 / 2) / math.sqrt(2 * math.pi)
    px = 0.5 * N(x, mu) + 0.5 * N(x, -mu)
    post_c = 0.5 * N(x, mu) / px
    out = {}
    for w in ws:
        t = N(x, mu) * post_c ** w
        t /= t.sum() * dx
        out[w] = {"mean": float((x * t).sum() * dx), "post": float((post_c * t).sum() * dx),
                  "px": float((px * t).sum() * dx)}
    return out


def addition_summary(seeds=(0, 1, 2), steps: int = 4000, eval_every: int = 1000, run=None) -> dict:
    """Mean, min and max over seeds of the three accuracies (in %) at every evaluation step."""
    run = run or two_digit_addition
    hists = [run(seed=s, steps=steps, eval_every=eval_every) for s in seeds]
    out = {}
    for k, (step, _) in enumerate(hists[0]):
        out[step] = {name: (100 * sum(h[k][1][name] for h in hists) / len(hists),
                            100 * min(h[k][1][name] for h in hists), 100 * max(h[k][1][name] for h in hists))
                     for name in hists[0][k][1]}
    return out


# ---------------------------------------------- post-training:n2
def rm_convexity_check(seed: int = 0, n: int = 40, d: int = 4, l2: float = 1e-3) -> dict:
    """The chapter's bradley_terry_loss on random pairs: gradient against central differences, smallest Hessian
    eigenvalue (>= 0), the loss along t * w0 on separable data (decreasing to 0, never reached), and the norm of the
    regularized minimizer against the bound sqrt(log 2 / l2) that follows from L(w*) <= L(0) = log 2."""
    import numpy as np
    rng = np.random.default_rng(seed)
    pw, pl = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    w = rng.normal(size=d)
    _, g = post.bradley_terry_loss(w, pw, pl, l2)
    eps, num = 1e-6, np.zeros(d)
    for k in range(d):
        e = np.zeros(d)
        e[k] = eps
        num[k] = (post.bradley_terry_loss(w + e, pw, pl, l2)[0] - post.bradley_terry_loss(w - e, pw, pl, l2)[0]) / (2 * eps)
    D = pw - pl
    z = D @ w
    sig = 1 / (1 + np.exp(-z))
    H = (D.T * (sig * (1 - sig))) @ D / n + 2 * l2 * np.eye(d)
    w0 = rng.normal(size=d)                                   # separable: flip pairs so that every d_i . w0 > 0
    flip = (D @ w0) < 0
    Ws, Ls = np.where(flip[:, None], pl, pw), np.where(flip[:, None], pw, pl)
    sep = [post.bradley_terry_loss(t * w0, Ws, Ls, 0.0)[0] for t in (1, 10, 100)]
    wr = np.zeros(d)
    for _ in range(20000):                                    # gradient descent on the regularized separable loss
        wr -= 1.0 * post.bradley_terry_loss(wr, Ws, Ls, l2)[1]
    return {"grad_err": float(np.max(np.abs(g - num))), "hess_min": float(np.linalg.eigvalsh(H).min()),
            "sep_losses": sep, "w_norm": float(np.linalg.norm(wr)), "bound": math.sqrt(math.log(2) / l2),
            "grad_at_min": float(np.linalg.norm(post.bradley_terry_loss(wr, Ws, Ls, l2)[1]))}
