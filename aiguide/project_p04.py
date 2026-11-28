"""Reference solution of project P04, milestones 0-3 (Appendix F): a small Vietnamese GPT from scratch.

Corpus. The repository holds no licensed third-party Vietnamese corpus, and the only Vietnamese text the chapters use
(aiguide.nlp.CORPUS, 48 sentences, about 2.8 kB) is far too small to pretrain anything. The reference solution therefore
uses the Vietnamese prose of this book itself, whose author owns the rights: the vi.tex files of every chapter under
book/parts, read from git at the pinned commit COMMIT (so the corpus never changes when chapters are edited), with LaTeX
markup, mathematics, code and tables removed, split into paragraphs (one paragraph = one document). It is about 0.9
million characters of technical Vietnamese: enough to run every step of the pipeline on one CPU thread in a few minutes,
far too small and too narrow for a useful language model.

Pipeline: NFC and one tone-mark style (milestone 0); MinHash deduplication, a document-level split and a contamination
check; byte-level BPE trained on the training documents only; the chapter's GPT (aiguide.mini_gpt) with the causal,
parameter-count, initial-loss and overfitting checks (milestone 1); a grid of 3 widths x 3 token budgets against the
best add-k n-gram model (milestone 2); the KV cache of aiguide.inference and a comparison of decoding strategies
(milestone 3). Requires numpy and torch.
"""
import math
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "8e05d0b"


# ---------------------------------------------- listings
TONES = "\u0300\u0301\u0303\u0309\u0323"   # grave, acute, tilde, hook, dot


def unify_tone(word):
    """Old-style tone placement for open syllables ending in oa, oe,
    uy (hoà -> hòa, thuỷ -> thủy); 'qu' + y is left alone."""
    d = unicodedata.normalize("NFD", word)
    marks = [c for c in d if c in TONES]
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES))
    m = re.fullmatch(r"(.*?)(o[ae]|uy)", base, flags=re.I)
    if not marks or not m or m.group(1)[-1:].lower() == "q":
        return word
    v = len(m.group(1))                      # tone goes on this vowel
    return unicodedata.normalize(
        "NFC", base[:v + 1] + marks[0] + base[v + 1:])


SPLIT = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def encode(text, ranks, cache):
    """Byte-level BPE: split into chunks, then in each chunk merge
    the pair learned earliest until no learned pair is left."""
    out = []
    for chunk in SPLIT.findall(text):
        if chunk not in cache:
            w = list(chunk.encode("utf-8"))
            while len(w) > 1:
                pairs = [(ranks.get(p, 1 << 30), i)
                         for i, p in enumerate(zip(w, w[1:]))]
                r, i = min(pairs)
                if r == 1 << 30:
                    break
                w[i:i + 2] = [256 + r]
            cache[chunk] = w
        out.extend(cache[chunk])
    return out


def decode(ids, vocab):
    """Concatenate the bytes of the tokens, then decode UTF-8."""
    return b"".join(vocab[t] for t in ids).decode("utf-8")


def splits_character(token_bytes):
    """A token starting with a UTF-8 continuation byte begins in
    the middle of a character."""
    return 0x80 <= token_bytes[0] <= 0xBF


def addk_logprob(counts, ctx_counts, V, k, ctx, tok):
    """log p(tok | ctx) of an add-k n-gram model."""
    return math.log((counts[ctx + (tok,)] + k) / (ctx_counts[ctx] + k * V))


# ---------------------------------------------- the corpus
DROP_ENV = ("equation|align|gather|multline|tikzpicture|table|tabular|xltabular|codeblock|figure|minted|verbatim|axis|"
            "longtable|tabularx")


def clean_tex(tex: str) -> list:
    """Vietnamese paragraphs of a chapter source: comments, display environments, mathematics and commands removed;
    paragraphs shorter than 200 characters or less than 70% letters are dropped."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{(" + DROP_ENV + r")\*?\}.*?\\end\{\1\*?\}", "\n\n", tex, flags=re.S)
    tex = re.sub(r"\\\[.*?\\\]", " ", tex, flags=re.S)
    tex = re.sub(r"\$[^$]*\$", " ", tex)
    tex = re.sub(r"\\num\{([^}]*)\}", r"\1", tex)
    tex = re.sub(r"\\term\{([^}]*)\}\{[^}]*\}", r"\1", tex)
    tex = re.sub(r"\\(cref|Cref|label|cite|ref|eqref|pageref|pycode|filepath|includegraphics|url|href|begin|end|section|"
                 r"subsection|chapter|wstep|todoverify)\*?(\[[^]]*\])?(\{[^}]*\})*", " ", tex)
    tex = re.sub(r"\\[a-zA-Z]+\*?(\[[^]]*\])?", " ", tex)
    tex = tex.replace("~", " ").replace("{", "").replace("}", "").replace("\\", "")
    out = []
    for p in re.split(r"\n\s*\n", tex):
        p = re.sub(r"\s+([,.;:!?)])", r"\1", " ".join(p.split()))
        if len(p) >= 200 and sum(c.isalpha() for c in p) / len(p) >= 0.7:
            out.append(p)
    return out


def raw_documents(commit: str = COMMIT) -> list:
    """Paragraphs of every book/parts/**/vi.tex at the pinned commit, in path order."""
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout
    files = sorted(f for f in git("ls-tree", "-r", "--name-only", commit, "book/parts").split() if f.endswith("/vi.tex"))
    return [p for f in files for p in clean_tex(git("show", f"{commit}:{f}"))]


def normalize(docs: list) -> tuple:
    """NFC, then old-style tone placement; the share of documents changed by each step and the tone-style counts."""
    nfc = [unicodedata.normalize("NFC", d) for d in docs]
    tone = [re.sub(r"\w+", lambda m: unify_tone(m.group(0)), d) for d in nfc]
    words = Counter(w.lower() for d in nfc for w in re.findall(r"\w+", d))
    new_style = sum(n for w, n in words.items() if unify_tone(w) != w)
    old_style = sum(n for w, n in words.items() if unify_tone(w) == w and re.search(r"(?<!q)(o[ae]|uy)$", strip_tone(w))
                    and any(c in TONES for c in unicodedata.normalize("NFD", w)))
    stats = {"docs": len(docs), "nfc_changed": sum(a != b for a, b in zip(docs, nfc)),
             "tone_changed": sum(a != b for a, b in zip(nfc, tone)), "old_style_words": old_style,
             "new_style_words": new_style}
    return tone, stats


def strip_tone(w: str) -> str:
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", w) if c not in TONES))


def word_ids(docs: list) -> list:
    """Each document as a list of integer word ids (lower case), so that shingle hashes are deterministic."""
    ids = {}
    return [[ids.setdefault(w, len(ids)) for w in re.findall(r"\w+", d.lower())] for d in docs]


def dedup(docs: list, threshold: float = 0.8, k: int = 3, num_hashes: int = 64) -> tuple:
    """MinHash (aiguide.pretraining.minhash_signature, word 3-shingles, 64 hashes): drop every document whose estimated
    Jaccard index with an earlier kept document is at least the threshold. Returns kept indices, dropped pairs and the
    largest estimate seen."""
    from aiguide.pretraining import minhash_signature
    W = word_ids(docs)
    S = np.array([minhash_signature(w, k, num_hashes) for w in W], dtype=np.uint64)
    keep, dropped, top = [], [], 0.0
    for i in range(len(docs)):
        if keep:
            est = (S[keep] == S[i]).mean(axis=1)
            j = int(est.argmax())
            top = max(top, float(est[j]))
            if est[j] >= threshold:
                dropped.append((i, keep[j], float(est[j])))
                continue
        keep.append(i)
    return keep, dropped, top


def max_test_jaccard(test: list, train: list, k: int = 3) -> float:
    """Exact largest Jaccard index (word 3-shingles) between any test document and any training document."""
    W = word_ids(test + train)
    from aiguide.pretraining import shingles
    sh = [shingles(w, k) for w in W]
    te, tr = sh[:len(test)], sh[len(test):]
    best = 0.0
    for a in te:
        for b in tr:
            inter = len(a & b)
            if inter:
                best = max(best, inter / len(a | b))
    return best


def train_bpe(texts: list, n_merges: int) -> list:
    """Byte-level BPE on the chunks of the texts (same split as `encode`): most frequent pair first, ties to the smaller
    pair; pair counts are updated incrementally. Returns the merges as (id, id) pairs; token 256 + r is merge r."""
    import heapq
    counts = Counter(c for t in texts for c in SPLIT.findall(t))
    words = [list(c.encode("utf-8")) for c in counts]
    freq = list(counts.values())
    pc, where = Counter(), defaultdict(set)
    for i, w in enumerate(words):
        for p in zip(w, w[1:]):
            pc[p] += freq[i]
            where[p].add(i)
    heap = [(-n, p) for p, n in pc.items()]
    heapq.heapify(heap)
    merges = []
    while len(merges) < n_merges and heap:
        n, p = heapq.heappop(heap)
        if pc.get(p, 0) != -n or n == 0:
            continue                                     # stale entry
        new = 256 + len(merges)
        merges.append(p)
        changed = set()
        for i in list(where[p]):
            w, f = words[i], freq[i]
            for q in zip(w, w[1:]):
                pc[q] -= f
                changed.add(q)
            nw, j = [], 0
            while j < len(w):
                if j + 1 < len(w) and (w[j], w[j + 1]) == p:
                    nw.append(new)
                    j += 2
                else:
                    nw.append(w[j])
                    j += 1
            words[i] = nw
            for q in zip(nw, nw[1:]):
                pc[q] += f
                where[q].add(i)
                changed.add(q)
        for q in changed:
            if pc[q] > 0:
                heapq.heappush(heap, (-pc[q], q))
            else:
                pc.pop(q, None)
    return merges


class Tokenizer:
    def __init__(self, merges: list):
        self.merges = merges
        self.ranks = {p: r for r, p in enumerate(merges)}
        self.vocab = [bytes([b]) for b in range(256)]
        for a, b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.cache = {}

    @property
    def V(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list:
        return encode(text, self.ranks, self.cache)

    def decode(self, ids) -> str:
        return decode(ids, self.vocab)


def sentences(docs: list) -> list:
    return [s for d in docs for s in re.split(r"(?<=[.!?])\s+", d) if s]


def prepare(commit: str = COMMIT, seed: int = 0) -> dict:
    """Documents, normalization statistics, deduplication and the document-level split (80% train, 10% validation,
    10% test, by a seeded permutation of the deduplicated documents)."""
    raw = raw_documents(commit)
    docs, norm = normalize(raw)
    keep, dropped, top = dedup(docs)
    kept = [docs[i] for i in keep]
    perm = np.random.default_rng(seed).permutation(len(kept))
    n_te = n_va = len(kept) // 10
    split = {"test": [kept[i] for i in perm[:n_te]], "val": [kept[i] for i in perm[n_te:n_te + n_va]],
             "train": [kept[i] for i in perm[n_te + n_va:]]}
    return {"docs": docs, "norm": norm, "keep": keep, "dropped": dropped, "split": split, "max_minhash": top,
            "chars": sum(len(d) for d in docs), "chars_dropped": sum(len(docs[i]) for i, _, _ in dropped)}


# ---------------------------------------------- milestone 0: tokenizer
MERGES = (256, 768, 1792)              # vocabularies of 512, 1024 and 2048 tokens


def tokenizer_experiment(merges=MERGES, d_model: int = 128) -> dict:
    """For each vocabulary size: BPE trained on the training documents; on the test documents, mean tokens per
    sentence, bytes per token, share of tokens that begin inside a character, exact round trip; on the whole training
    text, the number of tokens; embedding parameters V d and their share of a 2-layer GPT of width d_model."""
    from aiguide.attention import gpt_param_count
    data = prepare()
    sp = data["split"]
    test_sents = sentences(sp["test"])
    test_text = "\n".join(sp["test"])
    train_text = "\n".join(sp["train"])
    out = {"n_sentences": len(test_sents), "test_bytes": len(test_text.encode()), "norm": data["norm"],
           "n_docs": len(data["docs"]), "n_dropped": len(data["dropped"]), "chars": data["chars"],
           "chars_dropped": data["chars_dropped"], "max_minhash": data["max_minhash"],
           "max_test_jaccard": max_test_jaccard(sp["test"], sp["train"]), "n_split": {k: len(v) for k, v in sp.items()},
           "test_chars": len(test_text), "train_chars": len(train_text)}
    for m in merges:
        tok = Tokenizer(train_bpe(sp["train"], m))
        ids = tok.encode(test_text)
        per_sent = [len(tok.encode(s)) for s in test_sents]
        out[tok.V] = {"tokens_per_sentence": float(np.mean(per_sent)), "bytes_per_token": len(test_text.encode()) / len(ids),
                      "mid_char": float(np.mean([splits_character(tok.vocab[t]) for t in ids])),
                      "roundtrip": all(tok.decode(tok.encode(d)) == d for d in sp["test"]),
                      "train_tokens": len(tok.encode(train_text)), "embedding": tok.V * d_model,
                      "embedding_share": tok.V * d_model / gpt_param_count(tok.V, 128, d_model, 2)}
    return out


V_CHOSEN = 1024


def tokenized(n_merges: int = V_CHOSEN - 256) -> dict:
    """Train, validation and test streams (documents joined by a newline, each stream starting with one) as int64
    arrays, with the tokenizer and the character counts."""
    data = prepare()
    sp = data["split"]
    tok = Tokenizer(train_bpe(sp["train"], n_merges))
    out = {"tok": tok, "merges": tok.merges}
    for k, docs in sp.items():
        text = "\n".join(docs)
        out[k] = np.array(tok.encode("\n" + text), dtype=np.int64)
        out[k + "_chars"] = len(text)
    out["test_docs"] = sp["test"]
    return out


# ---------------------------------------------- milestone 1: the chapter's GPT on the tokenized corpus
def flops_estimate(V: int, d: int, L: int, T: int, B: int) -> int:
    """Matrix-multiply FLOPs of one training step. Forward, per
    sequence: L (24 T d^2 + 4 T^2 d) + 2 T d V (output layer);
    backward costs twice the forward."""
    return 3 * B * (L * (24 * T * d * d + 4 * T * T * d)
                    + 2 * T * d * V)


def m1_checks(d: int = 128, L: int = 2, T: int = 128, B: int = 8, overfit_steps: int = 300, seed: int = 0) -> dict:
    """Causal test, parameter count against the formula, loss at initialization against log V, FLOPs of one training
    step (estimate against torch's FLOP counter), and overfitting one fixed batch."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from aiguide.attention import gpt_param_count
    from aiguide.mini_gpt import GPT, GPTConfig
    from aiguide.pretraining import next_token_loss, one_thread
    data = tokenized()
    V = data["tok"].V
    tr = torch.from_numpy(data["train"])
    out = {"V": V, "logV": math.log(V)}
    with one_thread():
        torch.manual_seed(seed)
        model = GPT(GPTConfig(V, T, L, d // 32, d))
        out["params"] = sum(p.numel() for p in model.parameters())
        out["formula"] = gpt_param_count(V, T, d, L)
        model.eval()
        x = tr[1000:1000 + T].unsqueeze(0)
        y = x.clone()
        y[0, 100:] = (y[0, 100:] + 1) % V
        with torch.no_grad():
            lx, ly = model(x)[0], model(y)[0]
        out["causal_past_diff"] = float((lx[0, :100] - ly[0, :100]).abs().max())
        out["causal_future_changed"] = bool((lx[0, 100:] - ly[0, 100:]).abs().max() > 1e-4)
        g = torch.Generator().manual_seed(seed)
        idx = torch.randint(0, len(tr) - T - 1, (B,), generator=g)
        batch = torch.stack([tr[i:i + T + 1] for i in idx])
        with torch.no_grad():
            out["init_loss"] = float(next_token_loss(model, batch))
        model.train()
        counter = FlopCounterMode(display=False)
        with counter:
            next_token_loss(model, batch).backward()
        out["flops_measured"] = int(counter.get_total_flops())
        out["flops_estimate"] = flops_estimate(V, d, L, T, B)
        model.zero_grad()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        hist = []
        for s in range(overfit_steps + 1):
            loss = next_token_loss(model, batch)
            hist.append(loss.item())
            if s == overfit_steps:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        out["overfit"] = {s: hist[s] for s in (0, 50, 100, 200, 300) if s <= overfit_steps}
        out["overfit_first_below_0.1"] = next((s for s, v in enumerate(hist) if v < 0.1), None)
    return out


# ---------------------------------------------- milestone 2: pretraining grid and n-gram baseline
def stream_loss(model, seq: np.ndarray, T: int) -> float:
    """Total negative log-likelihood (nats) of seq[1:] given the previous tokens, in windows of T targets; the first
    target of each window sees one token of context."""
    import torch
    import torch.nn.functional as F
    n = (len(seq) - 1) // T * T
    x = torch.from_numpy(seq[:n]).view(-1, T)
    y = torch.from_numpy(seq[1:n + 1]).view(-1, T)
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(x), 64):
            logits, _ = model(x[i:i + 64])
            total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[i:i + 64].reshape(-1), reduction="sum").item()
    rest = seq[n:]                                         # the last, partial window
    if len(rest) > 1:
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(rest[:-1])[None])
            total += F.cross_entropy(logits[0], torch.from_numpy(rest[1:]), reduction="sum").item()
    return total


def train_lm(data: np.ndarray, V: int, d: int, budget: int, L: int = 2, T: int = 128, B: int = 8, lr: float = 3e-3,
             seed: int = 0):
    """AdamW, warm-up over 20 steps then linear decay, budget // (T B) steps of random windows (as
    aiguide.pretraining.train_gpt, for any vocabulary). Returns the model, its parameter count and the seconds taken."""
    import time
    import torch
    from aiguide.mini_gpt import GPT, GPTConfig
    from aiguide.pretraining import next_token_loss, one_thread
    t0 = time.perf_counter()
    with one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = GPT(GPTConfig(V, T, L, max(1, d // 32), d))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        steps = budget // (T * B)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (1 - s / steps))
        dt = torch.from_numpy(data)
        for _ in range(steps):
            idx = torch.randint(0, len(data) - T - 1, (B,), generator=g)
            loss = next_token_loss(model, torch.stack([dt[i:i + T + 1] for i in idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
    return model, sum(p.numel() for p in model.parameters()), time.perf_counter() - t0


GRID_WIDTHS = (32, 64, 128)
GRID_BUDGETS = (2 ** 20, 2 ** 21, 2 ** 22)


def pretraining_grid(widths=GRID_WIDTHS, budgets=GRID_BUDGETS, seed: int = 0) -> dict:
    """Test loss (nats/token), perplexity and bits per character of each width x budget, with 6 N D and the seconds
    of training (machine-dependent). Keeps the state of the best model (lowest validation loss)."""
    import torch
    from aiguide.pretraining import one_thread
    data = tokenized()
    V = data["tok"].V
    n_test, n_val = len(data["test"]) - 1, len(data["val"]) - 1
    out, best = {}, None
    for d in widths:
        for D in budgets:
            model, N, secs = train_lm(data["train"], V, d, D, seed=seed)
            with one_thread():
                te, va = stream_loss(model, data["test"], 128), stream_loss(model, data["val"], 128)
            out[(d, D)] = {"N": N, "loss": te / n_test, "ppl": math.exp(te / n_test),
                           "bpc": te / math.log(2) / data["test_chars"], "val_loss": va / n_val,
                           "flops": 6 * N * D, "seconds": secs}
            if best is None or va / n_val < out[best]["val_loss"]:
                best = (d, D)
                state = {k: v.clone() for k, v in model.state_dict().items()}
    out["best"] = best
    out["best_state"] = state
    return out


def ngram_counts(seq: np.ndarray, n: int) -> tuple:
    seq = seq.tolist()
    c, ctx = Counter(), Counter()
    for i in range(n - 1, len(seq)):
        g = tuple(seq[i - n + 1:i + 1])
        c[g] += 1
        ctx[g[:-1]] += 1
    return c, ctx


def ngram_nll(seq: np.ndarray, counts, ctx_counts, n: int, V: int, k: float) -> float:
    """Total -log p of seq[1:]; a target with fewer than n - 1 previous tokens uses only those it has (shorter
    contexts are counted by a separate model of that order)."""
    seq = seq.tolist()
    total = 0.0
    for i in range(1, len(seq)):
        h = min(n - 1, i)
        c, cc = counts[h], ctx_counts[h]
        total -= addk_logprob(c, cc, V, k, tuple(seq[i - h:i]), seq[i])
    return total


KS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)


def ngram_baseline(ks=KS) -> dict:
    """Add-k unigram, bigram and trigram models on the training stream; k and n chosen on the validation stream; test
    loss, perplexity and bits per character of every (n, k) and of the chosen one."""
    data = tokenized()
    V = data["tok"].V
    counts, ctxs = {}, {}
    for h in range(3):
        counts[h], ctxs[h] = ngram_counts(data["train"], h + 1)
    out = {"val": {}, "test": {}}
    for n in (1, 2, 3):
        for k in ks:
            cs = {h: counts[h] for h in range(n)}
            out["val"][(n, k)] = ngram_nll(data["val"], cs, ctxs, n, V, k) / (len(data["val"]) - 1)
    n, k = min(out["val"], key=out["val"].get)
    te = ngram_nll(data["test"], counts, ctxs, n, V, k)
    out.update(best=(n, k), loss=te / (len(data["test"]) - 1), ppl=math.exp(te / (len(data["test"]) - 1)),
               bpc=te / math.log(2) / data["test_chars"])
    for nn in (1, 2, 3):
        kk = min((kk for (m, kk) in out["val"] if m == nn), key=lambda kk: out["val"][(nn, kk)])
        out["test"][nn] = (kk, math.exp(ngram_nll(data["test"], counts, ctxs, nn, V, kk) / (len(data["test"]) - 1)))
    return out


def best_model():
    """The best model of the grid, rebuilt from its saved weights."""
    import torch
    from aiguide.memo import memo
    from aiguide.mini_gpt import GPT, GPTConfig
    g = memo(pretraining_grid)()
    d, _ = g["best"]
    V = tokenized()["tok"].V
    model = GPT(GPTConfig(V, 128, 2, max(1, d // 32), d))
    model.load_state_dict(g["best_state"])
    return model.eval()


# ---------------------------------------------- milestone 3: KV cache and decoding
def cache_logit_check(seed: int = 0, n_prompts: int = 4, prompt_len: int = 16, n_new: int = 112) -> dict:
    """Generate with and without the KV cache from test prompts; compare tokens, and the logits of the cached,
    token-by-token pass with one full pass over the generated sequence."""
    import torch
    from aiguide import inference as inf
    from aiguide.pretraining import one_thread
    model = best_model()
    data = tokenized()
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, len(data["test"]) - prompt_len, n_prompts)
    prompt = torch.from_numpy(np.stack([data["test"][p:p + prompt_len] for p in pos]))
    with one_thread():
        a = inf.generate(model, prompt, n_new, inf.picker(greedy=True), use_cache=True)
        b = inf.generate(model, prompt, n_new, inf.picker(greedy=True), use_cache=False)
        with torch.no_grad():
            full = model(a)[0]
            cache = inf.new_cache(model)
            step = [inf.forward(model, a[:, :prompt_len], cache)]
            for t in range(prompt_len, a.shape[1]):
                step.append(inf.forward(model, a[:, t:t + 1], cache))
        diff = (torch.cat(step, dim=1) - full).abs().max().item()
    return {"same_tokens": bool(torch.equal(a, b)), "max_logit_diff": diff}


def cache_timing(d: int = 128, L: int = 2, prompt_len: int = 63, n_new: int = 448, reps: int = 3) -> dict:
    """Seconds to generate n_new tokens with and without the cache (best of reps), for the best model's width and
    depth with a context of prompt_len + n_new + 1 = 512 positions. The chosen model was trained with 128 positions, so
    timing uses this same architecture at full context with random weights; time does not depend on weight values."""
    import time
    import torch
    from aiguide import inference as inf
    from aiguide.mini_gpt import GPT, GPTConfig
    from aiguide.pretraining import one_thread
    torch.manual_seed(0)
    model = GPT(GPTConfig(V_CHOSEN, prompt_len + n_new + 1, L, d // 32, d)).eval()
    prompt = torch.randint(0, V_CHOSEN, (1, prompt_len))
    out = {}
    with one_thread():
        for use in (True, False):
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                inf.generate(model, prompt, n_new, inf.picker(greedy=True), use_cache=use)
                best = min(best, time.perf_counter() - t0)
            out["cached" if use else "naive"] = best
    out["speedup"] = out["naive"] / out["cached"]
    return out


DECODING = (
    ("greedy", dict(greedy=True)),
    ("T=0.7", dict(temperature=0.7)),
    ("T=1.0", dict(temperature=1.0)),
    ("T=1.3", dict(temperature=1.3)),
    ("top-k=40", dict(top_k=40)),
    ("top-p=0.8", dict(top_p=0.8)),
    ("top-p=0.95", dict(top_p=0.95)),
)


def repeat_rate(seqs, start: int, n: int = 4) -> float:
    """Share of the n-grams of the continuation (from position start) that already occurred earlier in it."""
    rep = tot = 0
    for s in seqs:
        seen = set()
        for i in range(start, len(s) - n + 1):
            g = tuple(s[i:i + n])
            rep += g in seen
            tot += 1
            seen.add(g)
    return rep / tot


def decoding_experiment(n_prompts: int = 200, prompt_len: int = 16, n_new: int = 112, seed: int = 0) -> dict:
    """Continue n_prompts test prompts by n_new tokens with each strategy (and take the real continuation from the test
    stream as reference). Per strategy: 4-gram repeat rate within each continuation, number of distinct 2-grams and
    3-grams over all continuations, and perplexity of the continuations under the chosen add-k n-gram model of
    milestone 2. Also the decoded text of the samples, for reading."""
    import torch
    from aiguide import inference as inf
    from aiguide.memo import memo
    from aiguide.pretraining import one_thread
    model = best_model()
    data = tokenized()
    tok = data["tok"]
    ng = memo(ngram_baseline)()
    n, k = ng["best"]
    counts, ctxs = {}, {}
    for h in range(n):
        counts[h], ctxs[h] = ngram_counts(data["train"], h + 1)
    rng = np.random.default_rng(seed)
    L = prompt_len + n_new
    pos = np.sort(rng.choice(len(data["test"]) - L, n_prompts, replace=False))
    prompts = np.stack([data["test"][p:p + prompt_len] for p in pos])
    gens = {"test text": np.stack([data["test"][p:p + L] for p in pos])}
    with one_thread():
        for name, kw in DECODING:
            g = torch.Generator().manual_seed(seed)
            gens[name] = inf.generate(model, torch.from_numpy(prompts), n_new, inf.picker(gen=g, **kw)).numpy()
    out = {}
    for name, s in gens.items():
        nll = sum(-addk_logprob(counts[n - 1], ctxs[n - 1], tok.V, k, tuple(r[i - n + 1:i]), r[i])
                  for r in s.tolist() for i in range(prompt_len, L))
        cont = [r[prompt_len:] for r in s.tolist()]
        out[name] = {"repeat4": repeat_rate(s.tolist(), prompt_len),
                     "distinct2": len({tuple(c[i:i + 2]) for c in cont for i in range(len(c) - 1)}),
                     "distinct3": len({tuple(c[i:i + 3]) for c in cont for i in range(len(c) - 2)}),
                     "ngram_ppl": math.exp(nll / (n_prompts * n_new)),
                     "samples": [_text(tok, r) for r in s.tolist()]}
    return out


def _text(tok, ids) -> str:
    """Decoded text of a window; a character cut at either end of the window becomes U+FFFD."""
    return b"".join(tok.vocab[t] for t in ids).decode("utf-8", errors="replace")
