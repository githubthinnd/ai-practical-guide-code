"""Reference solution of project P05, a document question-answering assistant (Appendix F, milestones p05-m0..m5).

Everything runs offline and deterministically on the chapters' synthetic corpora, which stand in for a company's
internal documents: the Information Retrieval collection (aiguide.retrieval) for milestones 0--2 and the RAG knowledge
base (aiguide.rag) for milestones 3--5. No large model is called. The generator is a stand-in with stated behavior: it
reads the answer extractively from the context (aiguide.rag.read) and, with fixed probabilities, breaks the JSON,
cites a chunk that was not in the prompt, or adds a non-supporting citation. Human raters and the LLM judge of
milestone 5 are simulated with stated accuracies. With a real model and real raters the same code measures the same
quantities; only the measured values change. Requires numpy and torch (milestones 0--2).
"""
import functools
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np

from aiguide import rag
from aiguide.genai_eval import clustered_se, cohen_kappa, corrected_rate
from aiguide.prompting import mcnemar_exact, pack_context, parse_json, prompt_version, render_prompt, validate

REFUSE = "NOT_FOUND"
ANSWER_SCHEMA = {"type": "object", "required": ["answer", "citations"],
                 "properties": {"answer": {"type": "string"}}}


# ---------------------------------------------- listings
def pinned_search(index, encoder, query_vecs, k=10):
    """Search only with the encoder that built the index: the
    index stores the model id and a hash of the weights."""
    if (index["model"], index["version"]) != \
            (encoder["model"], encoder["version"]):
        raise ValueError("index built by another encoder version")
    S = query_vecs @ index["vectors"].T
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def filtered_search(hnsw, q, allowed, k=10, ef=80):
    """Access filter on the server: ANN candidates the caller may
    not read are dropped; if fewer than k remain, exact search
    over the allowed vectors only. Never returns a forbidden id."""
    cand, _ = hnsw.search(q, ef, ef)
    hits = [i for i in cand if allowed[i]][:k]
    if len(hits) < k:
        idx = np.flatnonzero(allowed)
        d = ((hnsw.X[idx] - q) ** 2).sum(1)
        hits = [int(i) for i in idx[np.argsort(d, kind="stable")[:k]]]
    return hits


def checked_answer(llm, prompt, context_ids, retries=2):
    """Parse, validate the schema, then check the meaning: every
    cited chunk must be one put in the prompt. Retry up to
    `retries` times; if all attempts fail, refuse."""
    for attempt in range(retries + 1):
        obj, errs = parse_json(llm(prompt, attempt))
        if not errs:
            errs = validate(obj, ANSWER_SCHEMA)
        if not errs:
            cited = obj["citations"]
            if not (isinstance(cited, list)
                    and set(cited) <= set(context_ids)):
                errs = ["citation outside the context"]
        if not errs:
            return obj, attempt + 1
    return {"answer": REFUSE, "citations": []}, None


# ---------------------------------------------- shared statistics
def boot_ci(x, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% interval of the mean, resampling items (queries, questions)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a proportion (stays inside [0, 1] when k = 0 or k = n)."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ---------------------------------------------- milestone 0: gold set, TF-IDF versus a sentence encoder
@functools.lru_cache(maxsize=None)
def models(seed: int = 0):
    """The Information Retrieval chapter's collection, bi-encoder and reranker (same seeds as its experiments)."""
    from aiguide import retrieval as R
    bench = R.Benchmark()
    bi = R.train_biencoder(bench.pairs, seed=seed)
    rr = R.train_reranker(bench, bi, seed=seed)
    return bench, bi, rr


def encoder_record(bi, name: str = "bienc-mean-64") -> dict:
    """Model id and version: the first 12 hex digits of SHA-256 over every weight tensor."""
    h = hashlib.sha256()
    for k, v in sorted(bi.state_dict().items()):
        h.update(k.encode() + v.detach().cpu().numpy().tobytes())
    return {"model": name, "version": h.hexdigest()[:12], "net": bi}


def encode(bi, toks_list) -> np.ndarray:
    import torch
    with torch.no_grad():
        return bi(toks_list).numpy()


def tfidf_scores(docs, queries) -> np.ndarray:
    """Cosine between TF-IDF vectors (aiguide.nlp.tfidf: raw counts times ln(N/df)); query terms unseen in the
    collection are ignored."""
    from aiguide.nlp import tfidf
    vecs, idf = tfidf([d["toks"] for d in docs])
    vocab = {t: i for i, t in enumerate(sorted(idf))}
    D = np.zeros((len(docs), len(vocab)))
    for r, v in enumerate(vecs):
        for t, x in v.items():
            D[r, vocab[t]] = x
    Qm = np.zeros((len(queries), len(vocab)))
    for r, q in enumerate(queries):
        for t, c in Counter(q["toks"]).items():
            if t in vocab:
                Qm[r, vocab[t]] = c * idf[t]
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    Qm /= np.maximum(np.linalg.norm(Qm, axis=1, keepdims=True), 1e-12)
    return Qm @ D.T


def m0_baseline(seed: int = 0) -> dict:
    """recall@10 and nDCG@10 of TF-IDF and of the bi-encoder on the 400 gold test queries, with bootstrap intervals
    per query and the paired difference (aiguide.retrieval.paired_test)."""
    from aiguide import retrieval as R
    bench, bi, _ = models(seed)
    enc = encoder_record(bi)
    index = {"model": enc["model"], "version": enc["version"],
             "vectors": encode(bi, [d["toks"] for d in bench.test_docs])}
    Qv = encode(bi, [q["toks"] for q in bench.test_q])
    dense_rank = pinned_search(index, enc, Qv, k=100)
    T = tfidf_scores(bench.test_docs, bench.test_q)
    runs = {"tfidf": [R.rank(T[i]) for i in range(len(bench.test_q))],
            "dense": [[int(j) for j in r] for r in dense_rank]}
    out = {"n_queries": len(bench.test_q), "kinds": dict(Counter(q["kind"] for q in bench.test_q)),
           "version": enc["version"]}
    per = {}
    for name, rk in runs.items():
        m = np.array([R.recall_rr_ndcg(r, q["rel"]) for r, q in zip(rk, bench.test_q)])
        per[name] = m
        out[name] = {"recall": float(m[:, 0].mean()), "recall_ci": boot_ci(m[:, 0]),
                     "ndcg": float(m[:, 2].mean()), "ndcg_ci": boot_ci(m[:, 2]),
                     "by_kind": {k: float(m[[q["kind"] == k for q in bench.test_q], 2].mean()) for k in ("sem", "id")}}
    out["diff_ndcg"] = R.paired_test(per["dense"][:, 2], per["tfidf"][:, 2])
    out["diff_recall"] = R.paired_test(per["dense"][:, 0], per["tfidf"][:, 0])
    return out


# ---------------------------------------------- milestone 1: hybrid retrieval with reranking
def chain(q, bench, bi, D, rr, alpha: float, depth: int):
    """The full online chain for one query: BM25, query encoding, z-score fusion, rerank of the fused top `depth`."""
    from aiguide import retrieval as R
    import torch
    s_lex = bench.lex.scores(q["toks"])
    with torch.no_grad():
        s_den = (bi([q["toks"]]).numpy() @ D.T)[0]
        fused = R.rank(R.zscore_fusion(s_lex, s_den, alpha))
        cand = fused[:depth]
        sc = [rr.score(q["toks"], bench.test_docs[i]["toks"], bench.lex.idf).item() for i in cand]
    return [cand[i] for i in R.rank(sc, depth)] + fused[depth:], fused


def m1_validation(seed: int = 0, alphas=(0.1, 0.2, 0.3, 0.5), depths=(20, 50, 100)) -> dict:
    """Choices made on held-out validation queries (the chapter's seeds 5 and 6): BM25 versus dense, RRF versus
    z-score fusion over alpha, and the reranking depth."""
    from aiguide import retrieval as R
    import torch
    bench, bi, rr = models(seed)
    docs = R.make_docs(2000, range(R.CONCEPTS), seed=5, prefix="v")
    qs = R.make_queries(docs, 300, 100, seed=6)
    lex = R.Lexical(docs)
    S = R.dense_scores(bi, docs, qs)
    L = [lex.scores(q["toks"]) for q in qs]
    runs = {"bm25": [R.rank(x) for x in L], "dense": [R.rank(S[i]) for i in range(len(qs))]}
    runs["rrf"] = [R.reciprocal_rank_fusion([a, b])[:100] for a, b in zip(runs["bm25"], runs["dense"])]
    for a in alphas:
        runs[f"z{a}"] = [R.rank(R.zscore_fusion(L[i], S[i], a)) for i in range(len(qs))]
    out = {name: R.evaluate(r, qs) for name, r in runs.items()}
    best_alpha = max(alphas, key=lambda a: out[f"z{a}"]["all"][2])
    fused = runs[f"z{best_alpha}"]
    for depth in depths:
        rer = []
        with torch.no_grad():
            for q, f in zip(qs, fused):
                cand = f[:depth]
                sc = [rr.score(q["toks"], docs[i]["toks"], lex.idf).item() for i in cand]
                rer.append([cand[i] for i in R.rank(sc, depth)] + f[depth:])
        out[f"rerank{depth}"] = R.evaluate(rer, qs)
    out["best_alpha"] = best_alpha
    return out


def m1_test(seed: int = 0, alpha: float = 0.2, depth: int = 50) -> dict:
    """The chosen system on the 400 test queries: recall@50 of the candidate layer (fused top 50), nDCG@10 of the
    final list per query kind, and the paired difference to BM25."""
    from aiguide import retrieval as R
    bench, bi, rr = models(seed)
    D = encode(bi, [d["toks"] for d in bench.test_docs])
    final, cands, bm25 = [], [], []
    for q in bench.test_q:
        f, fused = chain(q, bench, bi, D, rr, alpha, depth)
        final.append(f)
        cands.append(fused)
        bm25.append(R.rank(bench.lex.scores(q["toks"])))
    out = {"final": R.evaluate(final, bench.test_q), "bm25": R.evaluate(bm25, bench.test_q)}
    rec50 = defaultdict(list)
    for c, q in zip(cands, bench.test_q):
        r = R.recall_rr_ndcg(c, q["rel"], k=50)[0]
        rec50[q["kind"]].append(r)
        rec50["all"].append(r)
    out["recall50"] = {k: float(np.mean(v)) for k, v in rec50.items()}
    out["diff"] = R.paired_test(R.per_query_ndcg(final, bench.test_q), R.per_query_ndcg(bm25, bench.test_q))
    return out


def chain_latency(seed: int = 0, alpha: float = 0.2, depths=(20, 50, 100)) -> dict:
    """Wall-clock p95 (milliseconds) of the full chain per test query, one thread. Not deterministic."""
    from aiguide import retrieval as R
    bench, bi, rr = models(seed)
    D = encode(bi, [d["toks"] for d in bench.test_docs])
    out = {}
    with R.one_thread():
        for depth in depths:
            ts = []
            for q in bench.test_q:
                t0 = time.perf_counter()
                chain(q, bench, bi, D, rr, alpha, depth)
                ts.append(1000 * (time.perf_counter() - t0))
            out[depth] = float(np.percentile(ts, 95))
    return out


# ---------------------------------------------- milestone 2: vector index with permission filtering
GROUPS = ("public", "sales", "hr", "finance")


def m2_data(seed: int = 0):
    """Bi-encoder vectors of the 2000 test documents and 400 test queries, and one read-access group per document
    (60% public, the rest split over three departments)."""
    bench, bi, _ = models(seed)
    X = encode(bi, [d["toks"] for d in bench.test_docs]).astype(np.float32)
    Q = encode(bi, [q["toks"] for q in bench.test_q]).astype(np.float32)
    rng = np.random.default_rng(seed + 7)
    groups = rng.choice(len(GROUPS), len(X), p=[0.6, 0.15, 0.15, 0.1])
    return X, Q, groups


def m2_recall(seed: int = 0, nlist: int = 32, nprobes=(1, 4, 8), M: int = 16, efs=(10, 40, 80)) -> dict:
    """recall@10 against exact search and mean distance computations, for IVF and HNSW at three query settings."""
    from aiguide import vector_search as V
    X, Q, _ = m2_data(seed)
    G = V.exact_search(X, Q)
    ivf = V.IVF(X, nlist)
    h = V.HNSW(X, M=M)
    out = {"n": len(X), "d": X.shape[1], "links": h.links(), "layers": h.layer_sizes()}
    for p in nprobes:
        res = [ivf.search(q, 10, p) for q in Q]
        out[("ivf", p)] = (V.recall_at_k([r[0] for r in res], G), float(np.mean([r[1] for r in res])))
    for ef in efs:
        res = [h.search(q, 10, ef) for q in Q]
        out[("hnsw", ef)] = (V.recall_at_k([r[0] for r in res], G), float(np.mean([r[1] for r in res])))
    return out


def m2_permissions(seed: int = 0, M: int = 16, ef: int = 80) -> dict:
    """Server-side filtering for a public-only account. (1) Every forbidden document is used as the query itself
    (its own vector: the query contains exactly its content): how many forbidden ids come back. (2) recall@10 of the
    filtered search on the 400 test queries against exact search among the allowed documents."""
    from aiguide import vector_search as V
    X, Q, groups = m2_data(seed)
    h = V.HNSW(X, M=M)
    allowed = groups == 0
    forbidden = np.flatnonzero(~allowed)
    leaks = self_hits = 0
    for i in forbidden:
        hits = filtered_search(h, X[i], allowed, 10, ef)
        leaks += sum(not allowed[j] for j in hits)
        self_hits += i in hits
    idx = np.flatnonzero(allowed)
    truth = [idx[np.argsort(((X[idx] - q) ** 2).sum(1), kind="stable")[:10]] for q in Q]
    found = [filtered_search(h, q, allowed, 10, ef) for q in Q]
    unfiltered_leak = sum(int(not allowed[j]) for i in forbidden for j in h.search(X[i], 10, ef)[0])
    return {"forbidden": int(len(forbidden)), "allowed": int(allowed.sum()), "leaks": int(leaks),
            "self_hits": int(self_hits), "recall": V.recall_at_k(found, truth), "unfiltered_leaks": unfiltered_leak}


def m2_memory(seed: int = 0, M: int = 16, scale: int = 1_000_000) -> dict:
    """Memory estimate of the chapter's formula against the index actually built (float32 vectors plus 4 bytes per
    stored link), and the estimate at the planned scale."""
    from aiguide import vector_search as V
    X, _, _ = m2_data(seed)
    h = V.HNSW(X, M=M)
    est = V.index_bytes(len(X), X.shape[1], M=M)
    measured = X.nbytes + 4 * h.links()
    big = V.index_bytes(scale, X.shape[1], M=M)
    return {"estimate": est["raw"] + est["hnsw_links"], "measured": int(measured), "raw": est["raw"],
            "links_est": est["hnsw_links"], "links_measured": 4 * h.links(),
            "ratio": (est["raw"] + est["hnsw_links"]) / measured, "scale_bytes": big["raw"] + big["hnsw_links"]}


def m2_latency(seed: int = 0, M: int = 16, ef: int = 80) -> float:
    """Wall-clock p95 (milliseconds) of one filtered HNSW query (public account). Not deterministic."""
    from aiguide import vector_search as V
    X, Q, groups = m2_data(seed)
    h = V.HNSW(X, M=M)
    allowed = groups == 0
    ts = []
    for q in Q:
        t0 = time.perf_counter()
        filtered_search(h, q, allowed, 10, ef)
        ts.append(1000 * (time.perf_counter() - t0))
    return float(np.percentile(ts, 95))


# ---------------------------------------------- milestone 3: structured answers, a stand-in model, McNemar
SYN = dict(rag.SYN, battery=["battery", "cell", "charge"])         # a copy: aiguide.rag.SYN is not modified
RATES = {"malformed": 0.05, "foreign": 0.03, "extra": 0.02}       # stand-in model's error rates per attempt
SPEC = {"Role": "You answer questions about company documents.",
        "Task": "Answer the question using only the chunks in the input.",
        "Constraints": "Cite the id of every chunk you use. If the chunks do not state the answer, answer NOT_FOUND.",
        "Format": 'JSON: {"answer": string, "citations": [chunk ids]}'}
MODEL_ID = "standin-extractive-1"


def stand_in_llm(context, entity, attribute, key, rates=RATES):
    """The stand-in model: the extractive reader of aiguide.rag (first stated value for the entity and attribute in the
    context, with its chunk), wrapped in JSON. Per attempt, with fixed probabilities, the text is not valid JSON, cites
    a chunk id that is not in the context, or adds one in-context chunk that does not support the answer."""
    def call(prompt, attempt):
        rng = random.Random(f"{key}|{attempt}")
        value, cid = rag.read(context, entity, attribute, SYN)
        obj = {"answer": value or REFUSE, "citations": [cid] if cid else []}
        u = rng.random()
        if u < rates["malformed"]:
            return "Answer: " + json.dumps(obj)[:-1]
        u -= rates["malformed"]
        if u < rates["foreign"]:
            obj["citations"].append(f"x{rng.randrange(10 ** 6)}@0")
        elif u - rates["foreign"] < rates["extra"]:
            others = [c for c, _ in context if c != cid]
            if others:
                obj["citations"].append(rng.choice(others))
        return json.dumps(obj)
    return call


def build_prompt(question_toks, ctx) -> str:
    """The specification with the chunks fenced as data (aiguide.prompting.render_prompt)."""
    data = "question: " + " ".join(question_toks) + "\n" + "\n".join(f"[{cid}] {' '.join(t)}" for cid, t in ctx)
    return render_prompt(SPEC, data)


def select_chunks(retrieved, budget: int):
    """Chunks chosen by the chapter's greedy packing (score = reciprocal rank), in retrieval order."""
    chunks = [{"tokens": len(c["toks"]), "score": 1 / (r + 1)} for r, c in enumerate(retrieved)]
    return [retrieved[i] for i in pack_context(chunks, budget)]


def ask(q: dict, retriever, budget: int, allowed, size: int = 128, seed: int = 0, version: str = "",
        rates=RATES, latest: bool = True, rewrite: bool = True):
    """One question through the pipeline: rewrite, retrieve 2 x budget/size permitted current chunks, pack within
    the budget, prompt, stand-in model, checks with retries."""
    query = rag.expand_query(q["query"], SYN) if rewrite else q["query"]
    retrieved = retriever(query, max(1, 2 * budget // size), allowed=allowed, latest=latest)
    ctx_chunks = select_chunks(retrieved, budget)
    ctx = [(c["id"], c["toks"]) for c in ctx_chunks]
    prompt = build_prompt(q["query"], ctx)
    llm = stand_in_llm(ctx, q["entity"], q["attribute"], f"{seed}|{version}|{q['qid']}", rates)
    obj, attempts = checked_answer(llm, prompt, [c for c, _ in ctx])
    return obj, attempts, ctx_chunks, prompt


def m3_questions(kb, n: int = 600, seed: int = 1) -> list[dict]:
    return [dict(q, qid=i) for i, q in enumerate(rag.questions(kb, n, seed))]


def mcnemar_power(n: int, pb: float, pc: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test with n paired items, when a question is right only for A with
    probability pb and only for B with probability pc."""
    pd = pb + pc
    power = 0.0
    for m in range(n + 1):
        pm = math.comb(n, m) * pd ** m * (1 - pd) ** (n - m)
        if pm < 1e-15:
            continue
        rej = sum(math.comb(m, c) * (pc / pd) ** c * (pb / pd) ** (m - c)
                  for c in range(m + 1) if mcnemar_exact(m - c, c) < alpha)
        power += pm * rej
    return power


def m3_experiment(seed: int = 0, budgets=(256, 512), n: int = 600, pb: float = 0.01, pc: float = 0.05) -> dict:
    """Prompt A packs 256 tokens of context, prompt B 512 (same specification). Valid-output rate after at most two
    retries, citations outside the context, accuracy and the exact McNemar test; the evaluation-set size is chosen by
    the power to detect a 4-point gain with 6% discordant questions (pb, pc)."""
    kb = rag.KnowledgeBase()
    retriever = rag.Retriever(kb.store(128, 3))
    qs = m3_questions(kb, n)
    out, right = {"model": MODEL_ID}, {}
    for name, budget in zip("AB", budgets):
        valid = foreign = first = 0
        attempts = Counter()
        right[name] = []
        versions = set()
        for q in qs:
            obj, att, ctx_chunks, prompt = ask(q, retriever, budget, {"public"}, seed=seed, version=name)
            versions.add(prompt_version(build_prompt(["{question}"], [("{id}", ["{chunk}"])]) + str(budget)))
            ids = {c["id"] for c in ctx_chunks}
            valid += att is not None
            first += att == 1
            attempts[att] += 1
            foreign += any(c not in ids for c in obj["citations"])
            right[name].append(obj["answer"] == q["answer"])
        out[name] = {"budget": budget, "valid": valid / n, "first_try": first / n, "foreign": foreign,
                     "accuracy": sum(right[name]) / n, "attempts": dict(attempts), "version": versions.pop()}
    b = sum(a and not c for a, c in zip(right["A"], right["B"]))
    c = sum(c and not a for a, c in zip(right["A"], right["B"]))
    out.update(b=b, c=c, p=mcnemar_exact(b, c), n=n)
    sizes = [100, 200, 300, 400, 500, 600]
    out["power"] = {m: mcnemar_power(m, pb, pc) for m in sizes}
    out["n_min"] = next(m for m in range(50, 2000, 10) if mcnemar_power(m, pb, pc) >= 0.8)
    return out


# ---------------------------------------------- milestone 4: the pipeline with layer-by-layer evaluation
USERS = {"public": {"public"}, "internal": {"public", "internal"}}


def gold_set(kb, seed: int = 1) -> list[dict]:
    """600 warranty/returns questions (public user), 100 battery questions no document answers, 100 discount questions
    from a public user (stated only in restricted sheets: the right answer is to refuse) and 100 from an internal user."""
    qs = [dict(q, user="public", kind=q["attribute"]) for q in rag.questions(kb, 600, seed)]
    rng = random.Random(seed + 10)
    for _ in range(100):
        p = f"p{rng.randrange(rag.N_PRODUCTS):03d}"
        qs.append({"entity": p, "attribute": "battery", "query": [p, rng.choice(SYN["battery"])], "answer": None,
                   "user": "public", "kind": "battery"})
    for user in ("public", "internal"):
        for _ in range(100):
            p = f"p{rng.randrange(rag.N_PRODUCTS):03d}"
            qs.append({"entity": p, "attribute": "discount", "query": [p, rng.choice(SYN["discount"])],
                       "answer": kb.truth[p]["discount"] if user == "internal" else None, "user": user,
                       "kind": f"discount-{user}"})
    return [dict(q, qid=i) for i, q in enumerate(qs)]


def has_fact(toks, entity, attribute, value=None) -> bool:
    names = set(SYN[attribute])
    return any(toks[i] == entity and toks[i + 1] in names and toks[i + 2] == "is" and
               (value is None or toks[i + 3] == value) for i in range(len(toks) - 3))


def classify(q, obj, attempts, ctx_chunks, gold_ids) -> str:
    """One outcome per question, as in the chapter's failure table."""
    answer = obj["answer"]
    if q["answer"] is None:
        return "refused correctly" if answer == REFUSE else "answered without content"
    if answer == q["answer"]:
        return "correct"
    if attempts is None:
        return "invalid output after retries"
    if not gold_ids:
        return "fact split by chunking"
    if not any(c["id"] in gold_ids for c in ctx_chunks):
        return "missed by retrieval"
    return "wrong reading of the context"


def m4_experiment(seed: int = 0, size: int = 128, overlap: int = 3, budget: int = 256) -> dict:
    """Layer-by-layer evaluation of the assembled pipeline on the gold set: R, a_in, faithfulness, citation
    precision, correct refusals, stale or forbidden citations, and the failure table."""
    kb = rag.KnowledgeBase()
    store = kb.store(size, overlap)
    by_id = {c["id"]: c for c in store}
    retrievers = {u: rag.Retriever(store) for u in USERS}
    qs = gold_set(kb)
    table, rows = Counter(), []
    for q in qs:
        allowed = USERS[q["user"]]
        gold_ids = set() if q["answer"] is None else {
            c["id"] for c in store if c["group"] in allowed and c["version"] == c["latest"]
            and has_fact(c["toks"], q["entity"], q["attribute"], q["answer"])}
        obj, att, ctx_chunks, _ = ask(q, retrievers[q["user"]], budget, allowed, size, seed, "B")
        outcome = classify(q, obj, att, ctx_chunks, gold_ids)
        table[outcome] += 1
        cited = [by_id[c] for c in obj["citations"]]
        support = [c["id"] for c in cited if has_fact(c["toks"], q["entity"], q["attribute"], obj["answer"])]
        rows.append({"q": q, "answer": obj["answer"], "outcome": outcome, "reached": bool(gold_ids & {c["id"] for c in ctx_chunks}),
                     "cited": obj["citations"], "support": support,
                     "bad_meta": sum(c["version"] != c["latest"] or c["group"] not in allowed for c in cited)})
    answerable = [r for r in rows if r["q"]["answer"] is not None]
    reached = [r for r in answerable if r["reached"]]
    answered = [r for r in rows if r["answer"] != REFUSE]
    prec = [len(r["support"]) / len(r["cited"]) for r in answered if r["cited"]]
    unans = [r for r in rows if r["q"]["answer"] is None]
    return {"n": len(qs), "unanswerable": len(unans), "R": len(reached) / len(answerable),
            "a_in": sum(r["outcome"] == "correct" for r in reached) / len(reached),
            "accuracy": sum(r["outcome"] == "correct" for r in answerable) / len(answerable),
            "faithful": sum(bool(r["support"]) for r in answered) / len(answered),
            "citation_precision": float(np.mean(prec)), "answered": len(answered),
            "refusal": sum(r["answer"] == REFUSE for r in unans) / len(unans),
            "bad_meta": sum(r["bad_meta"] for r in rows), "table": dict(table),
            "wrong_unassigned": sum(r["outcome"] not in table for r in rows), "rows": rows}


# ---------------------------------------------- milestone 5: calibrated evaluation and a regression gate
def m5_size_and_topics(m4: dict, half: float = 0.03) -> dict:
    """Outcome accuracy (right answer or right refusal) over the gold set, the normal-approximation size for a
    +/-3-point interval, and intervals with the standard error clustered by document (product)."""
    from aiguide.genai_eval import items_for_halfwidth
    rows = m4["rows"]
    ok = np.array([r["outcome"] in ("correct", "refused correctly") for r in rows], float)
    g = np.array([r["q"]["entity"] for r in rows])
    acc = float(ok.mean())
    se_c = clustered_se(ok, g)
    se_n = float(ok.std(ddof=1) / math.sqrt(len(ok)))
    out = {"accuracy": acc, "n": len(ok), "n_needed": items_for_halfwidth(acc, half), "half_clustered": 1.96 * se_c,
           "half_naive": 1.96 * se_n, "ci": (acc - 1.96 * se_c, acc + 1.96 * se_c), "topics": {}}
    for kind in ("warranty", "returns", "battery", "discount-public", "discount-internal"):
        m = np.array([r["q"]["kind"] == kind for r in rows])
        k, n = int(ok[m].sum()), int(m.sum())
        out["topics"][kind] = (k, n, wilson(k, n))
    return out


def baseline_faithful(qs) -> list[bool]:
    """Faithfulness of a baseline that cuts 16-token chunks, reads stale versions and guesses the most common value
    when the context lacks the fact: True when the cited chunk states the answer for that entity and attribute."""
    kb = rag.KnowledgeBase()
    retriever = rag.Retriever(kb.store(16))
    prior = {a: Counter(kb.truth[f"p{i:03d}"][a] for i in range(rag.N_PRODUCTS)).most_common(1)[0][0]
             for a in ("warranty", "returns")}
    out = []
    for q in qs:
        value, cited, ctx = rag.answer(q, retriever, k=16, latest=False, allowed={"public"},
                                       fallback=prior[q["attribute"]])
        toks = next((c["toks"] for c in ctx if c["id"] == cited), [])
        out.append(cited is not None and has_fact(toks, q["entity"], q["attribute"], value))
    return out


def faithfulness_pool(m4: dict, n: int = 300, seed: int = 0) -> list[bool]:
    """Answers to rate for faithfulness: half from the current system, half from the baseline (so unfaithful answers
    exist). Returns the true labels."""
    rows = [r for r in m4["rows"] if r["answer"] != REFUSE]
    rng = random.Random(seed)
    current = [bool(r["support"]) for r in rng.sample(rows, n // 2)]
    kb = rag.KnowledgeBase()
    return current + baseline_faithful(rng.sample(rag.questions(kb, 600, 1), n // 2))


def simulated_raters(truth, acc: float, seed: int):
    """Two independent raters, each right with probability acc (simulated humans)."""
    rng = np.random.default_rng(seed)
    t = np.asarray(truth)
    return [np.where(rng.random(len(t)) < acc, t, ~t) for _ in range(2)]


def table2(x, y):
    return [[int(np.sum(x & y)), int(np.sum(x & ~y))], [int(np.sum(~x & y)), int(np.sum(~x & ~y))]]


def kappa_ci(x, y, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        ks.append(cohen_kappa(table2(x[i], y[i])))
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return float(lo), float(hi)


def m5_raters(truth, accs=(0.85, 0.95), seed: int = 0) -> dict:
    """p_o and kappa of two simulated raters with the first guideline and with the revised one."""
    out = {}
    for v, acc in enumerate(accs, 1):
        r1, r2 = simulated_raters(truth, acc, seed + v)
        t = table2(r1, r2)
        out[v] = {"acc": acc, "p_o": (t[0][0] + t[1][1]) / len(truth), "kappa": float(cohen_kappa(t)),
                  "kappa_ci": kappa_ci(r1, r2), "labels": r1, "second": r2}
    return out


def m5_judge(truth, human, eval_truth, sens: float = 0.95, spec: float = 0.85, n_boot: int = 2000,
             seed: int = 0) -> dict:
    """Stand-in LLM judge with stated sensitivity and specificity. S_e and S_p are measured against the human labels
    (adjudicated labels: a third rater settles the disagreements); the judge then rates a system's answers; the
    corrected rate has a bootstrap interval over both sets."""
    rng = np.random.default_rng(seed)
    def judge(t):
        t = np.asarray(t)
        return np.where(t, rng.random(len(t)) < sens, rng.random(len(t)) < 1 - spec)
    h = np.asarray(human)
    jc = judge(truth)
    se, sp = float(jc[h].mean()), float(1 - jc[~h].mean())
    je = judge(eval_truth)
    p = float(je.mean())
    est = corrected_rate(p, se, sp)
    bi = rng.integers(0, len(je), (n_boot, len(je)))
    bc = rng.integers(0, len(h), (n_boot, len(h)))
    hb, jb = h[bc], jc[bc]
    seb = (jb & hb).sum(1) / np.maximum(hb.sum(1), 1)
    spb = 1 - (jb & ~hb).sum(1) / np.maximum((~hb).sum(1), 1)
    eb = (je[bi].mean(1) + spb - 1) / (seb + spb - 1)
    raw = np.percentile(eb, [2.5, 97.5])
    lo, hi = np.clip(raw, 0, 1)
    return {"se": se, "sp": sp, "se_ci": wilson(int(jc[h].sum()), int(h.sum())),
            "sp_ci": wilson(int((~jc[~h]).sum()), int((~h).sum())), "n_pos": int(h.sum()), "n_neg": int((~h).sum()),
            "observed": p, "corrected": est, "ci": (float(lo), float(hi)), "ci_raw": (float(raw[0]), float(raw[1])), "n_eval": len(je),
            "true_rate": float(np.mean(eval_truth))}


def m5_success_probs(seeds=(0, 1, 2, 3, 4)) -> np.ndarray:
    """Per-question success probability of the current system, measured over runs of the stand-in model with
    different seeds (its only source of run-to-run variation)."""
    runs = [np.array([r["outcome"] in ("correct", "refused correctly") for r in m4_experiment(seed=s)["rows"]])
            for s in seeds]
    return np.mean(runs, axis=0)


def gate_simulation(p, drop: float, reps: int = 2000, seed: int = 0) -> float:
    """Share of CI runs blocked by the one-sided McNemar gate (aiguide.genai_eval.regression_gate) when the old
    version succeeds on question i with the measured p_i and the new one with max(p_i - drop, 0)."""
    from aiguide.genai_eval import regression_gate
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float)
    blocked = 0
    for _ in range(reps):
        old = rng.random(len(p)) < p
        new = rng.random(len(p)) < np.clip(p - drop, 0, 1)
        blocked += regression_gate(old, new)
    return blocked / reps


def m5_gate(p, reps: int = 2000) -> dict:
    out = {"mean": float(np.mean(p)), "var": float(np.var(p)), "n": len(p)}
    for drop in (0.0, 0.05):
        r = gate_simulation(p, drop, reps)
        out[drop] = (r, wilson(round(r * reps), reps))
    return out


def adjudicate(r1, r2, truth):
    """Labels where the two raters agree; disagreements settled by a third, senior rater (assumed right)."""
    r1, r2, t = map(np.asarray, (r1, r2, truth))
    return np.where(r1 == r2, r1, t)


def m5_report(m4: dict, seed: int = 0) -> dict:
    """Raters, adjudicated labels and the judge on the current system and on the baseline (600 questions each)."""
    truth = np.array(faithfulness_pool(m4, seed=seed))
    raters = m5_raters(truth, seed=seed)
    human = adjudicate(raters[2]["labels"], raters[2]["second"], truth)
    current = np.array([bool(r["support"]) for r in m4["rows"] if r["answer"] != REFUSE])
    base = np.array(baseline_faithful(rag.questions(rag.KnowledgeBase(), 600, 1)))
    return {"pool": len(truth), "pool_faithful": float(truth.mean()),
            "raters": {v: {k: x for k, x in d.items() if k not in ("labels", "second")} for v, d in raters.items()},
            "human_errors": int((human != truth).sum()),
            "current": m5_judge(truth, human, current, seed=seed), "baseline": m5_judge(truth, human, base, seed=seed)}
