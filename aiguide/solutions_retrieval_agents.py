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
