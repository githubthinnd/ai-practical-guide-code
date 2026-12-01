"""Worked answers to the [C] exercises of the part "Knowledge Systems, RAG and AI Agents" (Appendix E).

Each function reproduces one exercise and returns every intermediate printed in book/appendices/solutions/retrieval-agents.
Where an exercise refers to a chapter function, that function is called here. aiguide.retrieval imports numpy and
torch; aiguide.workflows needs numpy.
"""
import math

import numpy as np

from aiguide import agents as ag
from aiguide import rag
from aiguide import retrieval as ir
from aiguide import vector_search as vs
from aiguide import workflows as wf


# ---------------------------------------------- Information retrieval
DOCS = ["tôi thấy mạng chậm vào buổi tối", "tôi thấy hóa đơn tôi cao", "mạng của tôi mất từ tối qua"]
QUERY = "mạng chậm buổi tối"
LISTS = [list("ABCD"), list("CAEB")]


def information_retrieval_c1() -> dict:
    """BM25 of the chapter's three tickets for (k1, b) = (1.2, 0) and (2, 0.75)."""
    docs = [d.split() for d in DOCS]
    index, lengths = ir.build_index(docs), [len(d) for d in docs]
    avg = sum(lengths) / len(lengths)
    out = {}
    for name, k1, b in (("b0", 1.2, 0.0), ("k2", 2.0, 0.75)):
        s = ir.bm25_scores(QUERY.split(), index, lengths, k1=k1, b=b)
        norm = k1 * (1 - b + b * 7 / avg)
        out[name] = {"norm": norm, "frac": (k1 + 1) / (1 + norm), "d1": s[0], "d3": s[2], "d2": s.get(1, 0.0),
                     "ranking": sorted(range(3), key=lambda d: -s.get(d, 0.0))}
    out["idf_sum_d1"] = 2 * math.log(1.6) + 2 * math.log(1 + 2.5 / 1.5)
    return out


def rrf_scores(k):
    score = {}
    for ranking in LISTS:
        for r, d in enumerate(ranking, start=1):
            score[d] = score.get(d, 0.0) + 1 / (k + r)
    return score


def information_retrieval_c2() -> dict:
    s1, s60 = rrf_scores(1), rrf_scores(60)
    fused = ir.reciprocal_rank_fusion(LISTS, k=60)
    recall, rr, ndcg = ir.recall_rr_ndcg(fused, {"C", "E"}, k=3)
    return {"k1": s1, "k60": s60, "order1": ir.reciprocal_rank_fusion(LISTS, k=1), "order60": fused,
            "ratio1": s1["A"] / s1["D"], "ratio60": s60["A"] / s60["D"], "recall3": recall, "ndcg3": ndcg,
            "dcg3": 1 / math.log2(3), "idcg3": 1 + 1 / math.log2(3)}


def information_retrieval_c3(N: int = 2000, a: float = 5.0) -> dict:
    """z-scores (population standard deviation, as in zscore_fusion) with one and with two outstanding documents."""
    one = np.zeros(N)
    one[0] = a
    two = one.copy()
    two[1] = a
    z = lambda s: (s - s.mean()) / s.std()
    return {"z_one": float(z(one)[0]), "z_two": float(z(two)[0]),
            "formula_one": math.sqrt(N - 1), "formula_two": math.sqrt((N - 2) / 2)}


# ---------------------------------------------- Vector search
def vector_search_c1() -> dict:
    f32 = vs.index_bytes(5_000_000, 384, M=16, pq_m=48)
    f16 = vs.index_bytes(5_000_000, 384, M=16, bytes_per_float=2)
    return {"raw32": f32["raw"], "raw16": f16["raw"], "links": f32["hnsw_links"], "codes": f32["pq_codes"],
            "codebooks": f32["pq_codebooks"], "hnsw_total_gb": (f32["raw"] + f32["hnsw_links"]) / 1e9,
            "pq_ratio": 384 * 4 / 48}


C1 = np.array([[0.0, 0.0], [1.0, 1.0]])
C2 = np.array([[0.0, 1.0], [1.0, 0.0]])
Q = np.array([1.0, 0.0, 0.0, 1.0])


def vector_search_c2() -> dict:
    out = {}
    for name, v in (("x", [0.9, 1.2, 0.1, 0.8]), ("y", [0.2, 0.1, 0.9, 0.2])):
        v = np.array(v)
        d1, d2 = ((C1 - v[:2]) ** 2).sum(1), ((C2 - v[2:]) ** 2).sum(1)
        code = [int(d1.argmin()), int(d2.argmin())]
        out[name] = {"seg1": d1.tolist(), "seg2": d2.tolist(), "code": code,
                     "adc": float(vs.pq_adc(Q, [C1, C2], np.array([code]))[0]), "true": float(((Q - v) ** 2).sum())}
    return out


def vector_search_c3(N: int = 10**6, M: int = 32) -> dict:
    expected = [N * M ** -l for l in (1, 2, 3, 4)]
    top = sum(1 - (1 - M ** -l) ** N for l in range(1, 40))
    return {"expected": expected, "lnN": math.log(N), "lnM": math.log(M), "levels": math.log(N) / math.log(M),
            "top_exact": top, "p_level4": 1 - (1 - M ** -4) ** N, "layers_with_0": top + 1}


# ---------------------------------------------- RAG
def rag_c1(f: int = 12) -> dict:
    return {"intact128": 1 - (f - 1) / 128, "intact512": 1 - (f - 1) / 512, "overlap": f - 1,
            "growth": 128 / (128 - (f - 1))}


def rag_c2() -> dict:
    return {"before": rag.citation_scores(["c2", "c5", "c7"], ["c2", "c7"]),
            "after": rag.citation_scores(["c2", "c7"], ["c2", "c7"])}


def rag_c3() -> dict:
    acc = lambda R, a_in, a_out: R * a_in + (1 - R) * a_out
    base = acc(0.9, 0.85, 0.1)
    return {"base": base, "R95": acc(0.95, 0.85, 0.1), "ain90": acc(0.9, 0.9, 0.1),
            "gain_R": acc(0.95, 0.85, 0.1) - base, "gain_ain": acc(0.9, 0.9, 0.1) - base}


# ---------------------------------------------- AI agents
def agents_c1(p: float = 0.85, e_det: float = 0.1, e_sil: float = 0.05) -> dict:
    s33 = ag.loop_success(3, 3, p, e_det, e_sil)
    s34 = ag.loop_success(3, 4, p, e_det, e_sil)
    lim = ag.loop_limit(3, p, e_sil)
    return {"S33": s33, "S34": s34, "limit": lim, "open": ag.loop_success(3, 3, p, e_det, e_sil, closed=False),
            "ratio": p / (p + e_sil), "gain4": s34 - s33, "gain_inf": lim - s33, "silent_gap": 1 - lim}


def agents_c2() -> dict:
    return {"tau1": 5 / 0.01, "tau4": 5 / 0.04,
            "rule_ok": ag.needs_approval(501, 5, 0.01) and not ag.needs_approval(499, 5, 0.01)}


def agents_c3() -> dict:
    return {"pass2": ag.pass_hat_k(7, 10, 2), "pass5": ag.pass_hat_k(7, 10, 5), "pow2": 0.7 ** 2, "pow5": 0.7 ** 5}


# ---------------------------------------------- Workflow automation
def workflow_automation_c1() -> dict:
    process = [(n, t, 5 if i == 3 else w) for i, (n, t, w) in enumerate(wf.REFUND_PROCESS)]
    lt = wf.lead_time(process)
    base = sum(t + w for _, t, w in wf.REFUND_PROCESS)
    return {"L": lt["closed"], "eta": lt["touch_share"], "cut": (base - lt["closed"]) / base, "base": base,
            "LA": base - (3 + 120), "LB": base - 0.82 * (2 + 960)}


def workflow_automation_c2(k: int = 10, p: float = 0.05, llm_steps: int = 3, cost: float = 0.01, n: int = 10000) -> dict:
    q = (1 - p) ** k
    restart = wf.orchestration_closed_form("naive", p, k)
    durable = wf.orchestration_closed_form("durable", p, k)
    extra = restart["calls"] - durable["calls"]
    per_step = [(1 - p) ** (j - 1) / q for j in range(1, k + 1)]
    first = sum(per_step[:llm_steps]) - llm_steps / (1 - p)
    last = sum(per_step[-llm_steps:]) - llm_steps / (1 - p)
    return {"q": q, "pq": p * q, "restart": restart["calls"], "durable": durable["calls"], "extra": extra,
            "cost_even": extra * llm_steps / k * cost * n, "cost_first": first * cost * n, "cost_last": last * cost * n,
            "duplicates": restart["duplicates"]}


def workflow_automation_c3() -> dict:
    out = {}
    for r0 in (0.02, 0.005, 0.001):
        out[r0] = {"n95": wf.audit_size(r0, 0.95), "n99": wf.audit_size(r0, 0.99),
                   "raw95": math.log(0.05) / math.log(1 - r0), "raw99": math.log(0.01) / math.log(1 - r0),
                   "three": 3 / r0, "rule99": -math.log(0.01) / r0}
    out["ln05"], out["ln01"] = math.log(0.05), math.log(0.01)
    return out


# ============================================== [N] exercises
# ---------------------------------------------- information-retrieval:n1, n2
def rsj_idf(N: int, n: int) -> float:
    return math.log((N - n + 0.5) / (n + 0.5))


def bm25_idf(N: int, n: int) -> float:
    return math.log(1 + (N - n + 0.5) / (n + 0.5))


def information_retrieval_n1(N: int = 1000, n: int = 600) -> dict:
    return {"rsj": rsj_idf(N, n), "bm25": bm25_idf(N, n), "closed": math.log((N + 1) / (n + 0.5))}


def information_retrieval_n2(p: float = 0.5) -> dict:
    miss = {m: (1 - p) ** m for m in range(1, 8)}
    m_needed = next(m for m in range(1, 100) if (1 - p) ** m < 0.05)
    hetero = (0.1 ** 5 + 0.9 ** 5) / 2          # half the documents easy (p = 0.9), half hard (p = 0.1): mean p = 0.5
    return {"miss": miss, "m": m_needed, "hetero5": hetero}


# ---------------------------------------------- vector-search:n1, n2
def hnsw_levels(M: int = 16, n: int = 200000, seed: int = 0) -> dict:
    """Levels drawn exactly as the chapter's HNSW does, against P(l >= L) = M^-L and E[l] = 1/(M-1)."""
    import random
    rng = random.Random(seed)
    mL = 1 / math.log(M)
    lv = [int(-math.log(1 - rng.random()) * mL) for _ in range(n)]
    return {"mean": sum(lv) / n, "E": 1 / (M - 1), "tail": {L: sum(x >= L for x in lv) / n for L in (1, 2, 3)},
            "factor": 1 / (2 * M - 2), "upper_links": M / (M - 1)}


def pq_bias(seed: int = 0, n: int = 4000, d: int = 8, m: int = 2, ks: int = 16, reps: int = 4000) -> dict:
    """(a) Model of the exercise: fixed q, x and a random zero-mean error e independent of q: mean ADC minus the true
    squared distance equals E||e||^2. (b) A Lloyd quantizer (centroid = mean of its cell): averaged over the points of the
    data, the true squared distance equals ADC plus ||e||^2, the opposite sign."""
    rng = np.random.default_rng(seed)
    q, x = rng.normal(size=d), rng.normal(size=d)
    e = rng.normal(scale=0.3, size=(reps, d))
    adc = ((q - (x - e)) ** 2).sum(1)
    model = {"gap": float(adc.mean() - ((q - x) ** 2).sum()), "Ee2": float((e ** 2).sum(1).mean())}
    X = rng.normal(size=(n, d))
    ds = d // m
    Xt = np.empty_like(X)
    for i in range(m):
        sub = X[:, i * ds:(i + 1) * ds]
        C, a = vs.kmeans(sub, ks, iters=10, seed=seed + i)
        C = np.stack([sub[a == j].mean(0) if (a == j).any() else C[j] for j in range(ks)])   # centroids = cell means
        Xt[:, i * ds:(i + 1) * ds] = C[a]
    true = ((q - X) ** 2).sum(1).mean()
    adc_l = ((q - Xt) ** 2).sum(1).mean()
    return {"model": model, "lloyd_true": float(true), "lloyd_adc": float(adc_l),
            "lloyd_err": float(((X - Xt) ** 2).sum(1).mean())}


# ---------------------------------------------- rag:n1, n2
def split_overlap(c: int, f: int, o: int) -> float:
    """P(a fact of f tokens lies whole in no window), windows of c tokens with overlap o < f - 1."""
    return (f - 1 - o) / (c - o)


def split_enumerated(c: int, f: int, o: int, length: int = 2000) -> float:
    """Share of start positions (one full period, far from the document end) whose fact is in no window of chunk()."""
    starts = [s for s, _ in rag.chunk(list(range(length)), c, o)]
    period = c - o
    a0 = 10 * period
    split = sum(not any(s <= a and a + f <= s + c for s in starts) for a in range(a0, a0 + period))
    return split / period


def rag_n2(q: float = 0.9638, size: int = 64, budgets=(256, 1024, 4096)) -> dict:
    """Model: count right iff the n facts are all intact (prob q^n) and n <= k. Against the chapter's experiment."""
    kb = rag.KnowledgeBase()
    agg = rag.aggregation(kb, size=size, overlap=0, budgets=budgets)
    counts = agg["counts"]
    model = {b: sum(q ** n * (n <= b // size) for n in counts) / len(counts) for b in budgets}
    # realized: suppliers whose facts are all intact in the non-overlapping chunks
    from collections import Counter
    truth = Counter(kb.truth[f"p{i:03d}"]["supplier"] for i in range(rag.N_PRODUCTS))
    intact = Counter()
    for d in kb.docs:
        if d["group"] != "public" or not d["id"].startswith("p") or d["version"] != d["latest"]:
            continue
        p = d["id"].split("-")[0]
        chunks = [t for _, t in rag.chunk(d["toks"], size, 0)]
        intact[kb.truth[p]["supplier"]] += any(rag.has_fact(t, p, "supplier") for t in chunks)
    whole = [s for s in truth if intact[s] == truth[s]]
    realized = {b: sum(truth[s] <= b // size for s in whole) for b in budgets}
    return {"counts": counts, "model": model, "observed": {b: agg[b] for b in budgets}, "realized": realized,
            "q_measured": rag.intact_rate(kb, size), "q18": q ** 18, "q5": q ** 5}


# ---------------------------------------------- agents:n1, n2
def agents_n1(k: int = 5, p: float = 0.9, e_det: float = 0.07, e_sil: float = 0.03, n: int = 200000,
              seed: int = 0) -> dict:
    """Closed forms against the recursion with a huge budget and a simulation (mean actions overall and given success)."""
    import random
    rng = random.Random(seed)
    acts_all, acts_ok, ok = 0, 0, 0
    for _ in range(n):
        a, good = 0, True
        for _ in range(k):
            while True:
                a += 1
                u = rng.random()
                if u < p:
                    break
                if u < p + e_sil:
                    good = False
                    break
        acts_all += a
        if good:
            ok += 1
            acts_ok += a
    return {"S": (p / (p + e_sil)) ** k, "S_rec": ag.loop_success(k, 200, p, e_det, e_sil),
            "E": k / (p + e_sil), "sim_S": ok / n, "sim_E": acts_all / n, "sim_E_ok": acts_ok / ok}


def approval_cost_miss(tau: float, review_cost: float, error_rate: float, miss: float, amounts) -> float:
    """Expected cost per refund when the reviewer misses a wrong refund with probability `miss`."""
    a = list(amounts)
    return sum(review_cost + error_rate * miss * x if x > tau else error_rate * x for x in a) / len(a)


def agents_n2(h: float = 2.0, e: float = 0.02, miss: float = 0.25) -> dict:
    amounts = ag.refund_amounts()
    tau = h / (e * (1 - miss))
    cost = lambda t: approval_cost_miss(t, h, e, miss, amounts)
    grid = list(range(50, 301))
    best = min(grid, key=cost)
    return {"tau": tau, "cost_tau": cost(tau), "cost_100": cost(100), "cost_none": cost(1e9), "grid_best": best,
            "share_tau": sum(x > tau for x in amounts) / len(amounts),
            "share_100": sum(x > 100 for x in amounts) / len(amounts), "tau_half": h / (e * 0.5)}


# ---------------------------------------------- workflow-automation:n1, n2, n3
def restart_calls(k: int, p: float) -> dict:
    """E[calls of a failed run], expected failures, the sum, the closed form and the durable count."""
    q = (1 - p) ** k
    fail_len = sum(j * (1 - p) ** (j - 1) * p for j in range(1, k + 1)) / (1 - q)
    total = (1 - q) / q * fail_len + k
    return {"q": q, "fail_len": fail_len, "total": total, "closed": (1 - q) / (p * q), "durable": k / (1 - p),
            "sum_form": sum((1 - p) ** -i for i in range(1, k + 1))}


def routing_cost(theta: float, h: float = 1.0, E: float = 50.0, e_h: float = 0.02, a: float = 8.0,
                 b: float = 1.5) -> float:
    """Expected cost per case with independent review: h per routed case, E per error."""
    from scipy import integrate, stats
    d = stats.beta(a, b)
    A = integrate.quad(lambda s: (1 - s) * d.pdf(s), theta, 1)[0]
    F = d.cdf(theta)
    return h * F + E * (A + e_h * F)


def workflow_automation_n2(h: float = 1.0, E: float = 50.0, e_h: float = 0.02) -> dict:
    from scipy.optimize import minimize_scalar
    theta = 1 - e_h - h / E
    best = minimize_scalar(lambda t: routing_cost(t, h, E, e_h), bounds=(0.5, 0.999), method="bounded").x
    return {"theta": theta, "numeric": best, "costs": {t: routing_cost(t, h, E, e_h) for t in (0.9, theta, 0.99, 1.0)}}


def drain_waits(lam: float = 100.0, mu: float = 120.0, D: float = 30.0) -> dict:
    T = lam * D / (mu - lam)
    W = lambda t: D + lam * t / mu - t
    ts = np.linspace(0, D + T, 100001)
    return {"T": T, "window": D + T, "slope": 1 - lam / mu, "W0": W(0), "Wend": W(D + T),
            "mean": float(np.trapezoid(W(ts), ts) / (D + T)), "mean_closed": D / 2}


# ---------------------------------------------- rag:n2, the one question where the model and the table differ
def rag_n2_mismatch(size: int = 64, budgets=(1024, 4096)) -> list:
    """Questions where "all n facts intact and n <= k" disagrees with the chapter's count: (budget, supplier, n,
    facts intact in the chunks, facts that reached the context)."""
    from collections import Counter
    kb = rag.KnowledgeBase()
    truth = Counter(kb.truth[f"p{i:03d}"]["supplier"] for i in range(rag.N_PRODUCTS))
    intact = Counter()
    for d in kb.docs:
        if d["group"] != "public" or not d["id"].startswith("p") or d["version"] != d["latest"]:
            continue
        p = d["id"].split("-")[0]
        chunks = [t for _, t in rag.chunk(d["toks"], size, 0)]
        intact[kb.truth[p]["supplier"]] += any(rag.has_fact(t, p, "supplier") for t in chunks)
    retriever = rag.Retriever(kb.store(size, 0))
    out = []
    for b in budgets:
        for j in range(rag.N_SUPPLIERS):
            s = f"s{j:02d}"
            ctx = retriever(rag.expand_query([s, "supplier"], rag.SYN), b // size, allowed={"public"}, latest=True)
            seen = {c["toks"][i] for c in ctx for i in range(len(c["toks"]) - 3)
                    if c["toks"][i + 1] in rag.SYN["supplier"] and c["toks"][i + 2] == "is" and c["toks"][i + 3] == s}
            right = len(seen) == truth[s]
            model = intact[s] == truth[s] and truth[s] <= b // size
            if right != model:
                out.append((b, s, truth[s], intact[s], len(seen)))
    return out


# ================================================================ [A] exercises (Appendix E)
# ---------------------------------------------- Information retrieval [A]
def _ir_world():
    """The chapter's benchmark, bi-encoder, dense scores and reranker, built exactly as in main_comparison."""
    bench = ir.Benchmark()
    bi = ir.train_biencoder(bench.pairs)
    S = ir.dense_scores(bi, bench.test_docs, bench.test_q)
    reranker = ir.train_reranker(bench, bi)
    return bench, bi, S, reranker


def information_retrieval_a1(depth: int = 20) -> dict:
    """Judgments made from the top-20 of the old BM25 only: nDCG@10 with complete and with pooled judgments, and the
    share of each system's top-10 documents that were never judged."""
    res = ir.main_comparison()
    runs, qs = res["runs"], res["queries"]
    pooled = ir.pooling_bias(runs, qs, pool_from=("bm25",), depth=depth)
    unjudged = {}
    for name, r in runs.items():
        n = tot = 0
        for qi in range(len(qs)):
            pool = set(runs["bm25"][qi][:depth])
            top = r[qi][:10]
            n += sum(d not in pool for d in top)
            tot += len(top)
        unjudged[name] = n / tot
    return {"pooled": pooled, "unjudged": unjudged}


def information_retrieval_a2(depths=(10, 20, 30, 50, 100), alpha: float = 0.2) -> dict:
    """Rerank the fused top-d for several depths d: nDCG@10 over all test queries and pair scorings per query."""
    import torch
    bench, bi, S, reranker = _ir_world()
    dmax = max(depths)
    cands, scores = [], []
    with ir.one_thread(), torch.no_grad():
        for qi, q in enumerate(bench.test_q):
            fused = ir.rank(ir.zscore_fusion(bench.lex.scores(q["toks"]), S[qi], alpha))
            c = fused[:dmax]
            cands.append(fused)
            scores.append([reranker.score(q["toks"], bench.test_docs[i]["toks"], bench.lex.idf).item() for i in c])
    out = {}
    for d in depths:
        runs = []
        for fused, sc in zip(cands, scores):
            top = fused[:d]
            runs.append([top[i] for i in ir.rank(sc[:d], d)] + fused[d:])
        m = ir.evaluate(runs, bench.test_q)
        out[d] = {"ndcg": m["all"][2], "sem": m["sem"][2], "id": m["id"][2], "pairs": d}
    out["fused"] = ir.evaluate(cands, bench.test_q)["all"][2]
    return out


def information_retrieval_a3(alphas=tuple(round(0.1 * i, 1) for i in range(11))) -> dict:
    """Two fusion weights: one for queries with a token unknown to the bi-encoder, one for the others, each chosen on
    the chapter's validation collection (as in fusion_alpha_sweep), then applied to the test queries."""
    bench = ir.Benchmark()
    bi = ir.train_biencoder(bench.pairs)
    oov = lambda q: any(t not in bi.vocab for t in q["toks"])
    val_docs = ir.make_docs(2000, range(ir.CONCEPTS), seed=5, prefix="v")
    val_q = ir.make_queries(val_docs, 300, 100, seed=6)
    lex = ir.Lexical(val_docs)
    Sv = ir.dense_scores(bi, val_docs, val_q)
    best = {}
    val = {}
    for group in (True, False):
        idx = [i for i, q in enumerate(val_q) if oov(q) == group]
        val[group] = {a: float(np.mean([ir.recall_rr_ndcg(ir.rank(ir.zscore_fusion(lex.scores(val_q[i]["toks"]), Sv[i], a)),
                                                          val_q[i]["rel"])[2] for i in idx])) for a in alphas}
        best[group] = max(alphas, key=lambda a: (val[group][a], -a))
    St = ir.dense_scores(bi, bench.test_docs, bench.test_q)
    runs = [ir.rank(ir.zscore_fusion(bench.lex.scores(q["toks"]), St[i], best[oov(q)])) for i, q in enumerate(bench.test_q)]
    m = ir.evaluate(runs, bench.test_q)
    kinds = {k: sum(q["kind"] == k and oov(q) for q in bench.test_q) for k in ("sem", "id")}
    return {"alpha_oov": best[True], "alpha_other": best[False], "val": val, "sem": m["sem"][2], "id": m["id"][2],
            "all": m["all"][2], "recall": m["all"][0], "oov_by_kind": kinds,
            "n_oov_val": sum(oov(q) for q in val_q)}


# ---------------------------------------------- Vector search [A]
def vector_search_a1(nprobe: int = 4) -> dict:
    """The chapter's drift experiment, read as a diagnosis: per-group recall of the stale and retrained index, the
    largest list, and the share of new-topic vectors per list (how they crowd into old lists)."""
    r = vs.drift(nprobes=(nprobe, 8))
    X, Q, lab, qlab = vs.clustered_data()
    stale = vs.IVF(X, 100, train=X[lab < 40])
    new = lab >= 40
    share = [float(new[l].mean()) if len(l) else 0.0 for l in stale.lists]
    return {"drift": r, "lists_mostly_new": int(sum(s > 0.5 for s in share)),
            "new_in_mixed": float(np.mean([new[l].mean() > 0 and new[l].mean() < 1 for l in stale.lists if len(l)]))}


def _bi_embeddings():
    bench = ir.Benchmark()
    bi = ir.train_biencoder(bench.pairs)
    import torch
    with torch.no_grad():
        D = bi([d["toks"] for d in bench.test_docs]).numpy().astype(np.float32)
        Q = bi([q["toks"] for q in bench.test_q]).numpy().astype(np.float32)
    return D, Q


def vector_search_a2(nprobes=(1, 2, 4, 8, 16), efs=(10, 20, 40, 80, 160), Ms=(8, 16, 32), nlist: int = 45) -> dict:
    """Recall@10 and distance computations per query of IVF and HNSW on the bi-encoder embeddings of the 2000 test
    documents (the 400 test queries; exact neighbours by Euclidean distance on unit vectors = cosine). nlist ~ sqrt(N)."""
    D, Q = _bi_embeddings()
    G = vs.exact_search(D, Q)
    out = {"ivf": {}, "hnsw": {}}
    ivf = vs.IVF(D, nlist)
    for p in nprobes:
        res = [ivf.search(q, 10, p) for q in Q]
        out["ivf"][p] = (vs.recall_at_k([r[0] for r in res], G), float(np.mean([r[1] for r in res])))
    for M in Ms:
        h = vs.HNSW(D, M=M)
        row = {"links": h.links(), "bytes": vs.index_bytes(len(D), D.shape[1], M=M)["hnsw_links"]}
        for ef in efs:
            res = [h.search(q, 10, ef) for q in Q]
            row[ef] = (vs.recall_at_k([r[0] for r in res], G), float(np.mean([r[1] for r in res])))
        out["hnsw"][M] = row
    out["raw_bytes"] = len(D) * D.shape[1] * 4
    out["dim"] = D.shape[1]
    return out


def vector_search_a3(selectivities=(0.5, 0.3, 0.2, 0.15, 0.14, 0.13, 0.12, 0.11, 0.1, 0.05, 0.02, 0.01), candidates: int = 100, M: int = 16,
                     target: float = 0.95) -> dict:
    """Post-filtering (HNSW top-100, then filter) against exact pre-filtering on the chapter's data, for many
    selectivities. The rule: pre-filter when the estimated selectivity is below s*, else post-filter. s* is the smallest
    selectivity at which post-filtering still reaches the target recall; below it pre-filtering (recall 1) is used."""
    X, Q, _, _ = vs.clustered_data()
    h = vs.HNSW(X, M=M)
    attr = np.random.default_rng(1).random(len(X))
    rows = {}
    for s in selectivities:
        allowed = attr < s
        idx = np.where(allowed)[0]
        truth = [idx[np.argsort(((X[idx] - q) ** 2).sum(1))[:10]] for q in Q]
        post, cost = [], []
        for q in Q:
            cand, c = h.search(q, candidates, candidates)
            post.append([x for x in cand if allowed[x]][:10])
            cost.append(c)
        rows[s] = {"allowed": int(len(idx)), "post_recall": vs.recall_at_k(post, truth), "post_cost": float(np.mean(cost)),
                   "returned": float(np.mean([len(p) for p in post])), "pre_cost": int(len(idx))}
    ok = [s for s in selectivities if all(rows[t]["post_recall"] >= target for t in selectivities if t >= s)]
    s_star = min(ok) if ok else None
    for s, r in rows.items():
        use_pre = s_star is None or s < s_star
        r["rule"] = "pre" if use_pre else "post"
        r["rule_recall"] = 1.0 if use_pre else r["post_recall"]
        r["rule_cost"] = r["pre_cost"] if use_pre else r["post_cost"]
    return {"rows": rows, "s_star": s_star}


# ---------------------------------------------- RAG [A]
def rag_a2(budgets=(128, 256, 512, 1024), sizes=(16, 32, 64, 128, 256)) -> dict:
    """The chapter's chunking experiment (original queries and rewritten queries) for several context budgets."""
    kb = rag.KnowledgeBase()
    qs = rag.questions(kb)
    out = {}
    for b in budgets:
        out[b] = {}
        for c in sizes:
            if c > b:
                continue
            out[b][c] = {"raw": rag.run(kb, qs, size=c, budget=b, rewrite=False)["accuracy"],
                         "rewrite": rag.run(kb, qs, size=c, budget=b, rewrite=True)["accuracy"],
                         "reached_raw": rag.run(kb, qs, size=c, budget=b, rewrite=False)["reached"]}
        out[b]["best_raw"] = max((c for c in out[b]), key=lambda c: out[b][c]["raw"])
    return out


def rag_a3(size: int = 128) -> dict:
    """Conflict detection without version metadata: extract every "<entity> <attribute> is <value>" statement from
    the public chunks (attribute synonyms mapped to the attribute), and flag a chunk when another chunk states a
    different value for the same (entity, attribute). Truth: a chunk is conflicting when it states the warranty of an
    updated product (whichever version). Precision and recall over chunks and over products."""
    kb = rag.KnowledgeBase()
    store = [c for c in kb.store(size) if c["group"] == "public"]
    canon = {f: a for a, fs in rag.SYN.items() for f in fs}
    facts = {}
    stated = []
    for c in store:
        t = c["toks"]
        mine = set()
        for i in range(len(t) - 3):
            if t[i + 1] in canon and t[i + 2] == "is":
                key = (t[i], canon[t[i + 1]])
                facts.setdefault(key, set()).add(t[i + 3])
                mine.add(key)
        stated.append(mine)
    conflict_keys = {k for k, v in facts.items() if len(v) > 1}
    flagged = [bool(m & conflict_keys) for m in stated]
    truth = [any(k[1] == "warranty" and k[0] in kb.updated for k in m) for m in stated]
    tp = sum(f and t for f, t in zip(flagged, truth))
    prod_flag = {k[0] for k in conflict_keys}
    tpp = len(prod_flag & kb.updated)
    return {"chunks": len(store), "flagged": sum(flagged), "true": sum(truth), "tp": tp,
            "precision": tp / max(sum(flagged), 1), "recall": tp / max(sum(truth), 1),
            "products_flagged": len(prod_flag), "products_updated": len(kb.updated),
            "product_precision": tpp / max(len(prod_flag), 1), "product_recall": tpp / len(kb.updated)}


# ---------------------------------------------- Agents [A]
def old_refund_tool(db, order_id, amount, key, done):
    """The faulty production tool: idempotency is checked, but the caller makes a new key on every attempt, and the
    amount is not checked against the refundable balance."""
    if key in done:
        return done[key]
    order = db.get(order_id)
    if order is None:
        return {"error": "unknown order"}
    order["refunded"] += amount
    done[key] = {"ok": True, "refunded": amount}
    return done[key]


def lost_reply_retry(tool, amount_due: int = 80, attempts: int = 2) -> dict:
    """The incident: the first call is executed but its reply is lost, so the agent calls again with a new key."""
    db = {"A001": {"status": "delivered", "amount": amount_due, "refunded": 0}}
    done = {}
    replies = []
    for attempt in range(attempts):
        replies.append(tool(db, "A001", amount_due, f"A001:{attempt}", done))    # new key per attempt
    return {"refunded": db["A001"]["refunded"], "replies": replies}


def agents_a1() -> dict:
    return {"old": lost_reply_retry(old_refund_tool), "new": lost_reply_retry(ag.refund_tool)}


def agents_a2(share: float = 0.8, agent_unseen: float = 0.6, classify_acc: float = 0.95, unseen_steps: int = 5) -> dict:
    """Three architectures on a mix of 80% procedure tickets (the chapter's three types in equal shares) and 20%
    without a procedure. The router (one LLM call, accuracy classify_acc) also recognises 'no procedure'; a misrouted
    ticket is not resolved. An unseen ticket handled by the agent succeeds w.p. agent_unseen and costs the expected calls
    of a (unseen_steps + 1)-step loop."""
    t = ag.workflow_vs_agent()
    types = list(t)
    wf_ok = float(np.mean([t[k]["workflow"] for k in types]))
    ag_ok = float(np.mean([t[k]["agent"] for k in types]))
    ag_calls = float(np.mean([t[k]["agent_calls"] for k in types]))
    unseen_calls = ag.expected_actions(unseen_steps + 1, 0.9, 0.07, 0.03)
    out = {"workflow": {"resolved": share * wf_ok, "calls": share * 2 + (1 - share) * 1},
           "agent": {"resolved": share * ag_ok + (1 - share) * agent_unseen,
                     "calls": share * ag_calls + (1 - share) * unseen_calls},
           "hybrid": {"resolved": share * wf_ok + (1 - share) * classify_acc * agent_unseen,
                      "calls": share * 2 + (1 - share) * (1 + classify_acc * unseen_calls)}}
    out.update({"wf_ok": wf_ok, "ag_ok": ag_ok, "ag_calls": ag_calls, "unseen_calls": unseen_calls})
    return out


def memory_bm25(n_turns: int = 200, ages=(10, 40, 60, 100, 150), trials: int = 400, concepts: int = 60, k: int = 1,
                expand: bool = False, seed: int = 0) -> dict:
    """Retrieval memory with BM25 over turns. Each turn states one fact: a key made of two concepts (each written with
    one of three synonyms, as in the retrieval chapter), a value token and five filler words. A later query names the
    key with independently drawn synonyms. Hit: the turn that stated the fact is among the top k. With expand, the query
    lists all synonyms of its concepts (the rewriting of the RAG chapter)."""
    import random
    rng = random.Random(seed)
    out = {}
    for age in ages:
        hits = 0
        for _ in range(trials):
            keys = [tuple(sorted(rng.sample(range(concepts), 2))) for _ in range(n_turns)]
            turns = [[ir.word(c, rng.randrange(3)) for c in key] + [f"v{rng.randrange(1000):03d}"] +
                     [rng.choice(ir.FILLER) for _ in range(5)] for key in keys]
            target = n_turns - age
            qkey = keys[target]
            query = ([ir.word(c, s) for c in qkey for s in range(3)] if expand
                     else [ir.word(c, rng.randrange(3)) for c in qkey])
            index, lengths = ir.build_index(turns), [len(t) for t in turns]
            s = ir.bm25_scores(query, index, lengths)
            top = sorted(s, key=lambda i: (-s[i], -i))[:k]          # ties: the more recent turn first
            hits += target in top
        out[age] = hits / trials
    return out


def agents_a3() -> dict:
    return {"bm25": memory_bm25(), "bm25_k3": memory_bm25(k=3), "expanded": memory_bm25(expand=True),
            "summary": {a: ag.summary_survival(a, 30) for a in (10, 40, 60, 100, 150)}}


# ---------------------------------------------- Workflow automation [A]
def workflow_automation_a1(th: float = 0.8) -> dict:
    """What the 97% claim hides, read from the chapter's routing table: error rate inside the automated share and on
    the share sent to humans, at the claimed threshold 0.8 and at 0.9."""
    t = wf.routing_table()
    out = {"model_error": t["model_error"]}
    for x in (0.8, 0.9):
        r = t[x]
        out[x] = {"auto": r["auto"], "auto_error": r["auto_error"], "auto_rate": r["auto_error"] / r["auto"],
                  "human_rate": r["wrong_sent"] / r["human"], "blind": r["blind"]}
    out["n"] = wf.audit_size(0.03) if hasattr(wf, "audit_size") else None
    return out


def workflow_automation_a2(half: float = 0.05, beta: float = 0.3, z: float = 1.96, z1: float = 1.645,
                           th: float = 0.9) -> dict:
    """Seeded cases to estimate beta to +/- 0.05 (worst case and at the chapter's beta), the break-even beta at the
    threshold 0.9, and the seeded cases needed for a one-sided 95% bound to fall below it when the true beta is half of it."""
    t = wf.routing_table()[th]
    be = 0.02 * t["human"] / t["wrong_sent"]
    n_worst = math.ceil(z ** 2 * 0.25 / half ** 2)
    n_beta = math.ceil(z ** 2 * beta * (1 - beta) / half ** 2)
    b0 = be / 2
    n_sep = math.ceil(z1 ** 2 * b0 * (1 - b0) / (be - b0) ** 2)
    return {"n_worst": n_worst, "n_beta": n_beta, "break_even": be, "b0": b0, "n_sep": n_sep,
            "ci_half_at_beta": z * math.sqrt(beta * (1 - beta) / n_beta)}


def outage_sim_warmup(lam: float = 100.0, mu: float = 120.0, outage: float = 30.0, warm: float = 60.0,
                      factor: float = 0.8, horizon: float = 400.0, dt: float = 1 / 60, seed: int = 0) -> dict:
    """The chapter's outage_sim with a slow restart: the consumer serves factor * mu during the first `warm` minutes
    after it comes back, then mu."""
    rng = np.random.default_rng(seed)
    steps = int(horizon / dt)
    backlog = peak = 0.0
    drained_at = None
    for i in range(steps):
        t = i * dt
        backlog += rng.poisson(lam * dt)
        if t >= outage:
            rate = factor * mu if t < outage + warm else mu
            backlog = max(0.0, backlog - rate * dt)
        peak = max(peak, backlog)
        if t > outage and drained_at is None and backlog < lam * dt + 1:
            drained_at = t - outage
    return {"peak": peak, "drain": drained_at}


def warmup_fluid(lam: float, mu: float, outage: float, warm: float = 60.0, factor: float = 0.8) -> float:
    """Drain time of the fluid model with a slow restart."""
    q = lam * outage
    r1 = factor * mu - lam
    if r1 > 0 and q / r1 <= warm:
        return q / r1
    q2 = q - r1 * warm
    return warm + q2 / (mu - lam)


def workflow_automation_a3(lam: float = 100.0, outage: float = 30.0, target: float = 60.0) -> dict:
    """Drain time with the slow restart at mu = 120 (fluid and simulated), and the smallest mu (fluid, closed form;
    simulated, on a 0.5 grid) that drains within 60 minutes after a 30-minute outage."""
    fl = warmup_fluid(lam, 120.0, outage)
    sim = outage_sim_warmup(lam, 120.0, outage)
    mu_fluid = (lam * outage / target + lam) / 0.8
    mu = math.floor(mu_fluid)
    while True:
        d = outage_sim_warmup(lam, mu, outage, horizon=200.0)["drain"]
        if d is not None and d <= target:
            break
        mu += 0.5
    base = wf.outage_sim()
    return {"fluid": fl, "sim": sim, "base_sim": base, "base_fluid": wf.outage_fluid(lam, 120.0, outage)["drain"],
            "warm_net": 0.8 * 120 - lam, "backlog_after_warm": lam * outage - (0.8 * 120 - lam) * 60,
            "mu_fluid": mu_fluid, "mu_sim": mu, "drain_at_mu": outage_sim_warmup(lam, mu, outage, horizon=200.0)["drain"]}
