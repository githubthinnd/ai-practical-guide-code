"""Information retrieval (chapter: Information Retrieval).

Every experiment uses a synthetic collection whose relevance judgments are known by construction: 60 concepts,
each written with one of three synonymous surface forms, and one unique identifier per document. Semantic
queries name a document's two concepts with randomly chosen synonyms; identifier queries contain the document's
identifier. Runs on CPU in seconds (one thread). Requires numpy and torch.
"""
import copy
import math
import random
from collections import Counter, defaultdict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------- listings
def build_index(docs):
    """Inverted index: term -> list of (doc id, term frequency)."""
    index = defaultdict(list)
    for doc_id, toks in enumerate(docs):
        for term, tf in Counter(toks).items():
            index[term].append((doc_id, tf))
    return index


def bm25_scores(query, index, lengths, k1=1.2, b=0.75):
    """BM25 score of every document, touching only the postings
    of the query terms (term-at-a-time)."""
    N, avg = len(lengths), sum(lengths) / len(lengths)
    scores = defaultdict(float)
    for term in set(query):
        postings = index.get(term, [])
        df = len(postings)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for doc_id, tf in postings:
            norm = k1 * (1 - b + b * lengths[doc_id] / avg)
            scores[doc_id] += idf * tf * (k1 + 1) / (tf + norm)
    return scores


def info_nce_step(model, opt, queries, docs, tau=0.05):
    """One bi-encoder update with in-batch negatives: doc j != i
    is a negative for query i."""
    zq, zd = model(queries), model(docs)     # unit vectors
    logits = zq @ zd.T / tau
    loss = F.cross_entropy(logits, torch.arange(len(queries)))
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def reciprocal_rank_fusion(rankings, k=60):
    """RRF: each document scores sum of 1 / (k + rank)."""
    score = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            score[doc_id] += 1 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


def zscore_fusion(s_lex, s_dense, alpha):
    """Weighted sum of per-query standardized scores."""
    z_lex = (s_lex - s_lex.mean()) / (s_lex.std() + 1e-9)
    z_den = (s_dense - s_dense.mean()) / (s_dense.std() + 1e-9)
    return alpha * z_lex + (1 - alpha) * z_den


def recall_rr_ndcg(ranking, relevant, k=10):
    """recall@k, reciprocal rank and nDCG@k (binary relevance)."""
    top = ranking[:k]
    recall = len(set(top) & relevant) / len(relevant)
    first = [i for i, d in enumerate(ranking) if d in relevant]
    rr = 1 / (first[0] + 1) if first else 0.0
    dcg = sum(1 / math.log2(i + 2)
              for i, d in enumerate(top) if d in relevant)
    ideal = sum(1 / math.log2(i + 2)
                for i in range(min(len(relevant), k)))
    return recall, rr, dcg / ideal


# ---------------------------------------------- helpers
@contextmanager
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def rank(scores, top: int = 100) -> list[int]:
    """Document ids by decreasing score (ties broken by id)."""
    if isinstance(scores, dict):
        return sorted(scores, key=lambda d: (-scores[d], d))[:top]
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:top]]


def dense_vector(scores: dict, n: int) -> np.ndarray:
    v = np.zeros(n)
    for d, s in scores.items():
        v[d] = s
    return v


# ---------------------------------------------- the synthetic collection
CONCEPTS, SYNONYMS, N_FILLER = 60, 3, 30
FILLER = [f"f{i:02d}" for i in range(N_FILLER)]


def word(concept: int, form: int) -> str:
    """Surface form `form` (0, 1, 2) of a concept, e.g. k07a, k07b, k07c."""
    return f"k{concept:02d}{'abc'[form]}"


def make_docs(n: int, concepts, seed: int, prefix: str = "m") -> list[dict]:
    """Each document: a topic of two concepts (2-3 mentions each, random synonyms), two noise
    concept mentions, ten filler words and one unique identifier such as m0042."""
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        pair = tuple(sorted(rng.sample(list(concepts), 2)))
        toks = [word(c, rng.randrange(SYNONYMS)) for c in pair for _ in range(rng.randint(2, 3))]
        toks += [word(rng.choice(list(concepts)), rng.randrange(SYNONYMS)) for _ in range(2)]
        toks += [rng.choice(FILLER) for _ in range(10)]
        toks.append(f"{prefix}{i:04d}")
        rng.shuffle(toks)
        docs.append({"id": i, "pair": pair, "toks": toks, "ident": f"{prefix}{i:04d}"})
    return docs


def make_queries(docs, n_semantic: int, n_ident: int, seed: int) -> list[dict]:
    """Semantic query: the two topic concepts (random synonyms) and a filler word; relevant = every
    document with the same topic. Identifier query: identifier, one topic concept, a filler word;
    relevant = that document."""
    rng = random.Random(seed)
    by_pair = defaultdict(set)
    for d in docs:
        by_pair[d["pair"]].add(d["id"])
    queries = []
    for _ in range(n_semantic):
        d = rng.choice(docs)
        toks = [word(c, rng.randrange(SYNONYMS)) for c in d["pair"]] + [rng.choice(FILLER)]
        queries.append({"toks": toks, "rel": by_pair[d["pair"]], "kind": "sem"})
    for _ in range(n_ident):
        d = rng.choice(docs)
        toks = [d["ident"], word(rng.choice(d["pair"]), rng.randrange(SYNONYMS)), rng.choice(FILLER)]
        queries.append({"toks": toks, "rel": {d["id"]}, "kind": "id"})
    return queries


def training_pairs(queries, docs) -> list[tuple]:
    return [(q["toks"], docs[r]["toks"]) for q in queries for r in sorted(q["rel"])]


class Lexical:
    """BM25 over a document list, built on the inverted index of the listing."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.toks = [d["toks"] for d in docs]
        self.index = build_index(self.toks)
        self.lengths = [len(t) for t in self.toks]
        self.k1, self.b = k1, b

    def idf(self, term: str) -> float:
        df, N = len(self.index.get(term, [])), len(self.toks)
        return math.log(1 + (N - df + 0.5) / (df + 0.5))

    def scores(self, query) -> np.ndarray:
        return dense_vector(bm25_scores(query, self.index, self.lengths, self.k1, self.b), len(self.toks))


class BiEncoder(nn.Module):
    """Mean of token embeddings, a linear layer, unit length. Unknown tokens share one vector."""

    def __init__(self, vocab, dim: int = 64):
        super().__init__()
        self.vocab = {w: i for i, w in enumerate(vocab)}
        self.emb = nn.EmbeddingBag(len(vocab) + 1, dim, mode="mean")
        self.proj = nn.Linear(dim, dim)

    def forward(self, toks_list):
        unk = len(self.vocab)
        flat, offsets = [], []
        for toks in toks_list:
            offsets.append(len(flat))
            flat += [self.vocab.get(t, unk) for t in toks]
        return F.normalize(self.proj(self.emb(torch.tensor(flat), torch.tensor(offsets))), dim=1)

    def token_vectors(self) -> dict:
        """Projected, unit-length vector of every known token (used by the reranker)."""
        with torch.no_grad():
            V = F.normalize(self.proj(self.emb.weight[:-1]), dim=1)
        return {w: V[i] for w, i in self.vocab.items()}


def content_vocab() -> list[str]:
    return [word(c, s) for c in range(CONCEPTS) for s in range(SYNONYMS)] + FILLER


def train_biencoder(pairs, steps: int = 2000, batch: int = 128, seed: int = 0, model: BiEncoder | None = None,
                    lr: float = 3e-3, vocab=None) -> BiEncoder:
    with one_thread():
        g = random.Random(seed)
        torch.manual_seed(seed)
        model = model or BiEncoder(vocab or content_vocab())
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            b = g.sample(pairs, min(batch, len(pairs)))
            info_nce_step(model, opt, [q for q, _ in b], [d for _, d in b])
    return model


class Benchmark:
    """Training and test collections shared by the experiments of the chapter."""

    def __init__(self):
        all_c = range(CONCEPTS)
        self.train_docs = make_docs(4000, all_c, seed=1, prefix="t")
        self.train_q = make_queries(self.train_docs, 4000, 1000, seed=3)
        self.test_docs = make_docs(2000, all_c, seed=2, prefix="m")
        self.test_q = make_queries(self.test_docs, 300, 100, seed=4)
        self.lex = Lexical(self.test_docs)
        self.pairs = training_pairs(self.train_q, self.train_docs)


def dense_scores(model: BiEncoder, docs, queries) -> np.ndarray:
    """(queries x documents) cosine matrix."""
    with torch.no_grad():
        D = model([d["toks"] for d in docs])
        Q = model([q["toks"] for q in queries])
    return (Q @ D.T).numpy()


def evaluate(rankings, queries) -> dict:
    """Mean recall@10, MRR and nDCG@10 per query kind and overall."""
    per = defaultdict(list)
    for r, q in zip(rankings, queries):
        m = recall_rr_ndcg(r, q["rel"])
        per[q["kind"]].append(m)
        per["all"].append(m)
    return {k: tuple(float(x) for x in np.mean(v, 0)) for k, v in per.items()}


# ---------------------------------------------- reranker: query and document tokens interact
class InteractionReranker(nn.Module):
    """Scores a (query, document) pair jointly. For each query token: best and top-3 mean cosine
    to the document tokens (frozen bi-encoder token vectors), exact match, exact match x idf;
    a small MLP maps these four features to a score, summed over query tokens."""

    def __init__(self, token_vectors: dict):
        super().__init__()
        self.vec = token_vectors
        self.mlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))

    def features(self, q, d, idf) -> torch.Tensor:
        known = [t for t in d if t in self.vec]
        D = torch.stack([self.vec[t] for t in known])
        rows = []
        for t in q:
            if t in self.vec:
                sims = (D @ self.vec[t]).topk(min(3, len(known))).values
                best, mean3 = sims[0].item(), sims.mean().item()
            else:
                best = mean3 = -1.0                          # no embedding: only exact match can help
            exact = float(t in d)
            rows.append([best, mean3, exact, exact * idf(t)])
        return torch.tensor(rows)

    def score(self, q, d, idf) -> torch.Tensor:
        return self.mlp(self.features(q, d, idf)).sum()


def train_reranker(bench: Benchmark, bi: BiEncoder, n_queries: int = 2000, negatives: int = 7,
                   steps: int = 1500, seed: int = 0) -> InteractionReranker:
    """Listwise softmax over one positive and BM25 hard negatives from the training collection."""
    with one_thread():
        lex = Lexical(bench.train_docs)
        rng = random.Random(seed)
        groups = []
        for q in bench.train_q[:n_queries]:
            pos = bench.train_docs[rng.choice(sorted(q["rel"]))]["toks"]
            hard = [i for i in rank(lex.scores(q["toks"]), 30) if i not in q["rel"]]
            groups.append((q["toks"], pos, [bench.train_docs[i]["toks"] for i in rng.sample(hard, negatives)]))
        torch.manual_seed(seed)
        model = InteractionReranker(bi.token_vectors())
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        g = random.Random(seed)
        for _ in range(steps):
            q, pos, negs = g.choice(groups)
            s = torch.stack([model.score(q, x, lex.idf) for x in [pos] + negs])
            loss = F.cross_entropy(s[None], torch.tensor([0]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ---------------------------------------------- main comparison
def main_comparison(alpha: float = 0.2, rerank_depth: int = 50) -> dict:
    """BM25, dense, RRF, z-score fusion and reranking of the fused top-50 on the test queries."""
    bench = Benchmark()
    bi = train_biencoder(bench.pairs)
    S = dense_scores(bi, bench.test_docs, bench.test_q)
    reranker = train_reranker(bench, bi)
    runs = defaultdict(list)
    with one_thread(), torch.no_grad():
        for qi, q in enumerate(bench.test_q):
            s_lex = bench.lex.scores(q["toks"])
            r_lex, r_den = rank(s_lex), rank(S[qi])
            fused = rank(zscore_fusion(s_lex, S[qi], alpha))
            cand = fused[:rerank_depth]
            sc = [reranker.score(q["toks"], bench.test_docs[i]["toks"], bench.lex.idf).item() for i in cand]
            runs["bm25"].append(r_lex)
            runs["dense"].append(r_den)
            runs["rrf"].append(reciprocal_rank_fusion([r_lex, r_den])[:100])
            runs["zfusion"].append(fused)
            runs["rerank"].append([cand[i] for i in rank(sc, rerank_depth)] + fused[rerank_depth:])
    return {"metrics": {name: evaluate(r, bench.test_q) for name, r in runs.items()}, "runs": runs,
            "queries": bench.test_q}


def fusion_alpha_sweep(alphas=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9)) -> dict:
    """nDCG@10 of z-score fusion for several alpha, on held-out validation queries."""
    bench = Benchmark()
    bi = train_biencoder(bench.pairs)
    val_docs = make_docs(2000, range(CONCEPTS), seed=5, prefix="v")
    val_q = make_queries(val_docs, 300, 100, seed=6)
    lex = Lexical(val_docs)
    S = dense_scores(bi, val_docs, val_q)
    out = {}
    for a in alphas:
        runs = [rank(zscore_fusion(lex.scores(q["toks"]), S[i], a)) for i, q in enumerate(val_q)]
        out[a] = evaluate(runs, val_q)["all"][2]
    return out


def dense_size_sweep(sizes=((300, 500), (1000, 1000))) -> dict:
    """With weaker dense models (fewer training pairs): nDCG@10 of BM25, dense, RRF and z-fusion."""
    bench = Benchmark()
    out = {}
    for n, steps in sizes:
        pairs = random.Random(0).sample(bench.pairs, n)
        bi = train_biencoder(pairs, steps=steps)
        S = dense_scores(bi, bench.test_docs, bench.test_q)
        runs = defaultdict(list)
        for qi, q in enumerate(bench.test_q):
            s_lex = bench.lex.scores(q["toks"])
            r_lex, r_den = rank(s_lex), rank(S[qi])
            runs["dense"].append(r_den)
            runs["rrf"].append(reciprocal_rank_fusion([r_lex, r_den])[:100])
            runs["zfusion"].append(rank(zscore_fusion(s_lex, S[qi], 0.2)))
        out[n] = {k: evaluate(v, bench.test_q)["all"][2] for k, v in runs.items()}
    return out


# ---------------------------------------------- domain adaptation
def domain_adaptation(sizes=(30, 100, 300, 1000), steps: int = 300) -> dict:
    """A bi-encoder trained on concepts 0-29 is applied to a domain made of concepts 30-59 and fine-tuned
    on n domain pairs, with in-batch negatives only or with one BM25 hard negative per pair.
    Reports recall@10 on held-out domain and general semantic queries."""
    A, B = range(30), range(30, 60)
    gen_docs = make_docs(4000, A, seed=11, prefix="g")
    gen_q = make_queries(gen_docs, 4000, 1000, seed=12)
    dom_docs = make_docs(2000, B, seed=13, prefix="d")
    dom_q = [q for q in make_queries(dom_docs, 2000, 0, seed=14)]
    dom_test = make_docs(1000, B, seed=15, prefix="m")
    dom_tq = make_queries(dom_test, 300, 0, seed=16)
    gen_test = make_docs(1000, A, seed=17, prefix="m")
    gen_tq = make_queries(gen_test, 300, 0, seed=18)

    def recall(model, docs, qs):
        S = dense_scores(model, docs, qs)
        return float(np.mean([recall_rr_ndcg(rank(S[i]), q["rel"])[0] for i, q in enumerate(qs)]))

    base = train_biencoder(training_pairs(gen_q, gen_docs))
    lex_test = Lexical(dom_test)
    out = {"bm25": float(np.mean([recall_rr_ndcg(rank(lex_test.scores(q["toks"])), q["rel"])[0] for q in dom_tq])),
           "base": (recall(base, dom_test, dom_tq), recall(base, gen_test, gen_tq))}
    lex_dom = Lexical(dom_docs)
    rng = random.Random(0)
    triples = []
    for q in dom_q:
        hard = [i for i in rank(lex_dom.scores(q["toks"]), 20) if i not in q["rel"]]
        for r in sorted(q["rel"]):
            triples.append((q["toks"], dom_docs[r]["toks"], dom_docs[rng.choice(hard)]["toks"]))
    for n in sizes:
        sub = random.Random(1).sample(triples, n)
        plain = train_biencoder([(a, b) for a, b, _ in sub], steps=steps, batch=64, lr=1e-3,
                                model=copy.deepcopy(base))
        hard = finetune_hard(copy.deepcopy(base), sub, steps=steps)
        out[n] = {"inbatch": (recall(plain, dom_test, dom_tq), recall(plain, gen_test, gen_tq)),
                  "hard": (recall(hard, dom_test, dom_tq), recall(hard, gen_test, gen_tq))}
    return out


def finetune_hard(model: BiEncoder, triples, steps: int = 300, batch: int = 64, tau: float = 0.05,
                  seed: int = 0) -> BiEncoder:
    """In-batch negatives plus one hard negative per pair (the hard negatives join the candidate set)."""
    with one_thread():
        g = random.Random(seed)
        torch.manual_seed(seed)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(steps):
            b = g.sample(triples, min(batch, len(triples)))
            zq = model([q for q, _, _ in b])
            zd = model([d for _, d, _ in b] + [h for _, _, h in b])
            loss = F.cross_entropy(zq @ zd.T / tau, torch.arange(len(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ---------------------------------------------- evaluation methodology
def per_query_ndcg(runs, queries) -> np.ndarray:
    return np.array([recall_rr_ndcg(r, q["rel"])[2] for r, q in zip(runs, queries)])


def paired_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean difference a - b over queries, paired randomization (sign-flip) p-value and bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    diff = a - b
    observed = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    p = float((np.abs((signs * diff).mean(1)) >= abs(observed) - 1e-12).mean())
    boot = rng.choice(diff, size=(n_boot, len(diff))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(observed), "p": p, "ci": (float(lo), float(hi))}


def pooling_bias(runs: dict, queries, pool_from=("bm25",), depth: int = 10) -> dict:
    """nDCG@10 when only documents in the top-`depth` pool of `pool_from` runs were judged (unjudged
    documents count as non-relevant), versus the complete judgments known by construction."""
    out = {}
    pooled_q = []
    for qi, q in enumerate(queries):
        pool = set()
        for name in pool_from:
            pool |= set(runs[name][qi][:depth])
        pooled_q.append(dict(q, rel=q["rel"] & pool))
    keep = [i for i, q in enumerate(pooled_q) if q["rel"]]          # queries with a judged relevant doc
    for name, r in runs.items():
        full = np.mean([recall_rr_ndcg(r[i], queries[i]["rel"])[2] for i in keep])
        pooled = np.mean([recall_rr_ndcg(r[i], pooled_q[i]["rel"])[2] for i in keep])
        out[name] = (float(full), float(pooled))
    out["queries_kept"] = len(keep)
    return out
