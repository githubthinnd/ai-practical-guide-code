"""Designing retrieval-augmented generation systems (chapter: Designing Retrieval-Augmented Generation Systems).

No large model runs offline, so the generator is replaced by a deterministic extractive reader whose behavior is
stated exactly: it scans the context in order and returns the first value stated for the asked entity and attribute,
with the chunk it came from. What the experiments measure is therefore the pipeline, the part a RAG designer controls:
whether the needed fact reaches the context, intact, current and permitted. The knowledge base is synthetic, so every
answer is known: product sheets with facts written with one of three synonymous attribute names, superseded versions,
restricted documents, and suppliers that need a second hop. Retrieval is BM25 from aiguide.retrieval.
"""
import random
from collections import Counter, defaultdict

from aiguide.retrieval import bm25_scores, build_index


# ---------------------------------------------- listings
def chunk(tokens, size, overlap=0):
    """Fixed-size token windows; consecutive windows share
    `overlap` tokens, so a fact of length <= overlap + 1
    always lies whole inside some window."""
    step = size - overlap
    starts = range(0, max(len(tokens) - overlap, 1), step)
    return [(s, tokens[s:s + size]) for s in starts]


def read(context, entity, attribute, synonyms, fallback=None):
    """Extractive reader: the first "<entity> <attr> is <v>"
    stated in the context, with the chunk it came from;
    otherwise the fallback (None means abstain)."""
    names = set(synonyms[attribute])
    for chunk_id, toks in context:
        for i in range(len(toks) - 3):
            if (toks[i] == entity and toks[i + 1] in names
                    and toks[i + 2] == "is"):
                return toks[i + 3], chunk_id
    return fallback, None


def expand_query(query, synonyms):
    """Query rewriting by synonym expansion: every attribute
    name is replaced by all of its surface forms."""
    out = []
    for term in query:
        forms = [f for fs in synonyms.values() for f in fs
                 if term in fs]
        out += forms or [term]
    return out


def retrieve(query, store, k, allowed=None, latest=False):
    """BM25 over chunks, with metadata filters applied before
    ranking: access groups and, optionally, latest version."""
    keep = [c for c in store if
            (allowed is None or c["group"] in allowed) and
            (not latest or c["version"] == c["latest"])]
    index = build_index([c["toks"] for c in keep])
    lengths = [len(c["toks"]) for c in keep]
    s = bm25_scores(query, index, lengths)
    top = sorted(s, key=lambda i: (-s[i], i))[:k]
    return [keep[i] for i in top]


def citation_scores(cited, supporting):
    """Citation precision (cited chunks that support the
    answer) and recall (supporting chunks that are cited)."""
    hit = len(set(cited) & set(supporting))
    precision = hit / len(cited) if cited else 1.0
    recall = hit / len(supporting) if supporting else 1.0
    return precision, recall


# ---------------------------------------------- the synthetic knowledge base
SYN = {"warranty": ["warranty", "guarantee", "coverage"],
       "returns": ["returns", "refund", "exchange"],
       "supplier": ["supplier", "vendor", "maker"],
       "country": ["country", "origin", "nation"],
       "discount": ["discount", "rebate", "markdown"]}
VALUES = {"warranty": ["6", "12", "18", "24", "36"], "returns": ["7", "14", "30", "60"],
          "country": [f"c{i:02d}" for i in range(12)], "discount": ["10", "20", "30", "40"]}
N_PRODUCTS, N_SUPPLIERS, N_FILLER = 400, 40, 500
FACT_LEN = 4                                           # "<entity> <attribute> is <value>"


def fact(entity: str, attribute: str, value: str, rng: random.Random) -> list[str]:
    return [entity, rng.choice(SYN[attribute]), "is", value]


def filler_sentence(entity: str, rng: random.Random, mention: float = 1.0) -> list[str]:
    """A sentence that states no fact: 5--9 filler words, starting with the entity id with probability `mention`
    (real text mostly refers to the product without repeating its name)."""
    head = [entity] if rng.random() < mention else []
    return head + [f"f{rng.randrange(N_FILLER):03d}" for _ in range(rng.randint(5, 9))]


def document(entity: str, facts: list[list[str]], n_filler: int, rng: random.Random) -> list[str]:
    """Facts placed at random sentence positions among filler sentences."""
    sentences = [filler_sentence(entity, rng, mention=0.3) for _ in range(n_filler)]
    for f in facts:
        sentences.insert(rng.randrange(len(sentences) + 1), f)
    return [t for s in sentences for t in s]


class KnowledgeBase:
    """Documents with metadata, and the true values behind every question.

    Product p has warranty, returns and supplier facts. A quarter of the products were updated: a second version of the
    sheet changes the warranty and the first version stays in the store. Every product also has a restricted price
    sheet (group "internal") stating its discount. Catalog pages mention twelve products each but state no fact, so a
    product id alone does not find the right chunk. Supplier sheets state the supplier's country."""

    def __init__(self, seed: int = 0, n_filler: int = 80, n_catalog: int = 200):
        rng = random.Random(seed)
        self.docs, self.truth, self.updated = [], {}, set()
        for i in range(N_PRODUCTS):
            p = f"p{i:03d}"
            vals = {a: rng.choice(VALUES[a]) for a in ("warranty", "returns")}
            vals["supplier"] = f"s{rng.randrange(N_SUPPLIERS):02d}"
            forms = {a: rng.choice(SYN[a]) for a in vals}
            body = lambda v: document(p, [[p, forms[a], "is", v[a]] for a in v], n_filler, random.Random(f"{seed}-{p}"))
            if rng.random() < 0.25:
                old = dict(vals, warranty=rng.choice([w for w in VALUES["warranty"] if w != vals["warranty"]]))
                self.docs.append({"id": f"{p}-v1", "toks": body(old), "group": "public", "version": 1, "latest": 2})
                self.docs.append({"id": f"{p}-v2", "toks": body(vals), "group": "public", "version": 2, "latest": 2})
                self.updated.add(p)
            else:
                self.docs.append({"id": f"{p}-v1", "toks": body(vals), "group": "public", "version": 1, "latest": 1})
            disc = rng.choice(VALUES["discount"])
            self.docs.append({"id": f"{p}-price", "toks": document(p, [fact(p, "discount", disc, rng)], 6, rng),
                              "group": "internal", "version": 1, "latest": 1})
            self.truth[p] = dict(vals, discount=disc)
        for j in range(n_catalog):
            items = rng.sample(range(N_PRODUCTS), 12)
            sents = [filler_sentence(f"p{i:03d}", rng) for i in items for _ in range(2)]
            rng.shuffle(sents)
            self.docs.append({"id": f"cat{j:03d}-v1", "toks": [t for s_ in sents for t in s_], "group": "public",
                              "version": 1, "latest": 1})
        for j in range(N_SUPPLIERS):
            s = f"s{j:02d}"
            country = rng.choice(VALUES["country"])
            self.docs.append({"id": f"{s}-v1", "toks": document(s, [fact(s, "country", country, rng)], n_filler, rng),
                              "group": "public", "version": 1, "latest": 1})
            self.truth[s] = {"country": country}

    def store(self, size: int, overlap: int = 0) -> list[dict]:
        """Every document cut into chunks; each chunk keeps its document's metadata."""
        out = []
        for d in self.docs:
            for start, toks in chunk(d["toks"], size, overlap):
                out.append({"id": f"{d['id']}@{start}", "doc": d["id"], "toks": toks, "group": d["group"],
                            "version": d["version"], "latest": d["latest"]})
        return out


# ---------------------------------------------- questions and the pipeline
def questions(kb: KnowledgeBase, n: int = 600, seed: int = 1) -> list[dict]:
    """Single-hop questions "<product> <attribute name>?" with an attribute name drawn independently of the one the
    sheet uses (so the query and the document may use different synonyms)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = f"p{rng.randrange(N_PRODUCTS):03d}"
        a = rng.choice(["warranty", "returns"])
        out.append({"entity": p, "attribute": a, "query": [p, rng.choice(SYN[a])], "answer": kb.truth[p][a]})
    return out


class Retriever:
    """The listing's `retrieve`, with one inverted index per (filter, store) instead of one per query."""

    def __init__(self, store):
        self.store, self.cache = store, {}

    def __call__(self, query, k, allowed=None, latest=False):
        key = (None if allowed is None else frozenset(allowed), latest)
        if key not in self.cache:
            keep = [c for c in self.store if (allowed is None or c["group"] in allowed) and
                    (not latest or c["version"] == c["latest"])]
            self.cache[key] = (keep, build_index([c["toks"] for c in keep]), [len(c["toks"]) for c in keep])
        keep, index, lengths = self.cache[key]
        s = bm25_scores(query, index, lengths)
        return [keep[i] for i in sorted(s, key=lambda i: (-s[i], i))[:k]]


def answer(q: dict, retriever: Retriever, k: int = 5, rewrite: bool = False, latest: bool = False, allowed=None,
           fallback=None):
    query = expand_query(q["query"], SYN) if rewrite else q["query"]
    ctx = retriever(query, k, allowed=allowed, latest=latest)
    value, cited = read([(c["id"], c["toks"]) for c in ctx], q["entity"], q["attribute"], SYN, fallback)
    return value, cited, ctx


def has_fact(toks, entity: str, attribute: str, value: str | None = None) -> bool:
    names = set(SYN[attribute])
    return any(toks[i] == entity and toks[i + 1] in names and toks[i + 2] == "is" and
               (value is None or toks[i + 3] == value) for i in range(len(toks) - 3))


def intact_rate(kb: KnowledgeBase, size: int, overlap: int = 0) -> float:
    """Share of facts of the public product sheets that lie whole inside at least one chunk."""
    whole = total = 0
    for d in kb.docs:
        if d["group"] != "public" or not d["id"].startswith("p"):
            continue
        p = d["id"].split("-")[0]
        chunks = [t for _, t in chunk(d["toks"], size, overlap)]
        for a in ("warranty", "returns", "supplier"):
            total += 1
            whole += any(has_fact(t, p, a) for t in chunks)
    return whole / total


def run(kb: KnowledgeBase, qs, size: int = 64, overlap: int = 0, budget: int = 256, rewrite: bool = True,
        latest: bool = True, fallback_prior: bool = False) -> dict:
    """End-to-end accuracy, answer rate, the share of questions whose correct fact reached the context, and the
    faithfulness of the answers (supported by the cited chunk). The context holds budget // size chunks."""
    retriever = Retriever(kb.store(size, overlap))
    k = max(1, budget // size)
    prior = {a: Counter(kb.truth[p][a] for p in kb.truth if p.startswith("p")).most_common(1)[0][0]
             for a in ("warranty", "returns")}
    correct = answered = reached = faithful = 0
    acc_in = n_in = acc_out = 0
    for q in qs:
        fb = prior[q["attribute"]] if fallback_prior else None
        value, cited, ctx = answer(q, retriever, k, rewrite=rewrite, latest=latest, allowed={"public"}, fallback=fb)
        inside = any(has_fact(c["toks"], q["entity"], q["attribute"], q["answer"]) for c in ctx)
        ok = value == q["answer"]
        correct += ok
        answered += value is not None
        reached += inside
        if inside:
            n_in += 1
            acc_in += ok
        else:
            acc_out += ok
        if value is not None:
            faithful += cited is not None
    n = len(qs)
    return {"accuracy": correct / n, "answered": answered / n, "reached": reached / n,
            "acc_given_reached": acc_in / max(n_in, 1), "acc_given_missed": acc_out / max(n - n_in, 1),
            "faithful": faithful / max(answered, 1), "context_tokens": k * size}


# ---------------------------------------------- metadata: versions and permissions
def version_experiment(kb: KnowledgeBase, size: int = 128, budget: int = 256) -> dict:
    """Warranty questions on the updated products, with and without the latest-version filter."""
    retriever = Retriever(kb.store(size))
    k = budget // size
    out = {}
    for latest in (False, True):
        right = stale = 0
        for p in sorted(kb.updated):
            q = {"entity": p, "attribute": "warranty", "query": [p, "warranty"], "answer": kb.truth[p]["warranty"]}
            value, _, _ = answer(q, retriever, k, rewrite=True, latest=latest, allowed={"public"})
            right += value == q["answer"]
            stale += value is not None and value != q["answer"]
        out[latest] = {"accuracy": right / len(kb.updated), "stale": stale / len(kb.updated)}
    out["n"] = len(kb.updated)
    return out


def permission_experiment(kb: KnowledgeBase, size: int = 128, budget: int = 256, n: int = 200, seed: int = 2) -> dict:
    """Discount questions (stated only in restricted price sheets) asked by a public user, with the access filter
    applied before ranking or not at all, and by an internal user."""
    rng = random.Random(seed)
    products = [f"p{rng.randrange(N_PRODUCTS):03d}" for _ in range(n)]
    retriever = Retriever(kb.store(size))
    k = budget // size
    out = {}
    for name, allowed in (("public_no_filter", None), ("public_filtered", {"public"}),
                          ("internal_filtered", {"public", "internal"})):
        leaked = answered = 0
        for p in products:
            q = {"entity": p, "attribute": "discount", "query": [p, "discount"], "answer": kb.truth[p]["discount"]}
            value, _, _ = answer(q, retriever, k, rewrite=True, latest=True, allowed=allowed)
            leaked += value == q["answer"]
            answered += value is not None
        out[name] = leaked / n
        out[f"{name}_answered"] = answered / n
    return out


# ---------------------------------------------- multi-hop questions
def multi_hop(kb: KnowledgeBase, size: int = 128, budget: int = 256, n: int = 300, seed: int = 3) -> dict:
    """"Country of the supplier of <product>": one retrieval with every term, against two retrievals where the second
    query is rewritten with the supplier found by the first."""
    rng = random.Random(seed)
    retriever = Retriever(kb.store(size))
    k = budget // size
    one = two = hop1 = second_given_first = 0
    for _ in range(n):
        p = f"p{rng.randrange(N_PRODUCTS):03d}"
        s, truth = kb.truth[p]["supplier"], kb.truth[kb.truth[p]["supplier"]]["country"]
        query = expand_query([p, "supplier", "country"], SYN)
        ctx = [(c["id"], c["toks"]) for c in retriever(query, k, allowed={"public"}, latest=True)]
        found, _ = read(ctx, p, "supplier", SYN)
        country = read(ctx, found, "country", SYN)[0] if found else None
        one += country == truth
        q1 = {"entity": p, "attribute": "supplier", "query": [p, "supplier"]}
        found, _, _ = answer(q1, retriever, k, rewrite=True, latest=True, allowed={"public"})
        hop1 += found == s
        if found:
            q2 = {"entity": found, "attribute": "country", "query": [found, "country"]}
            ok = answer(q2, retriever, k, rewrite=True, latest=True, allowed={"public"})[0] == truth
            two += ok
            second_given_first += ok and found == s
    return {"one_step": one / n, "two_step": two / n, "first_hop": hop1 / n,
            "second_given_first": second_given_first / max(hop1, 1)}


# ---------------------------------------------- aggregation: text retrieval against a table
def extract_table(kb: KnowledgeBase, allowed=("public",)) -> dict:
    """Every "<entity> <attribute> is <value>" of the latest permitted documents, as entity -> attribute -> value."""
    canon = {f: a for a, fs in SYN.items() for f in fs}
    table = defaultdict(dict)
    for d in kb.docs:
        if d["group"] not in allowed or d["version"] != d["latest"]:
            continue
        t = d["toks"]
        for i in range(len(t) - 3):
            if t[i + 1] in canon and t[i + 2] == "is" and t[i] == d["id"].split("-")[0]:
                table[t[i]][canon[t[i + 1]]] = t[i + 3]
    return table


def aggregation(kb: KnowledgeBase, size: int = 64, overlap: int = 0, budgets=(256, 1024, 4096)) -> dict:
    """"How many products does supplier s supply?" for every supplier: count the distinct products whose supplier
    fact reaches the context, or count rows of the extracted table."""
    truth = Counter(kb.truth[f"p{i:03d}"]["supplier"] for i in range(N_PRODUCTS))
    retriever = Retriever(kb.store(size, overlap))
    out = {"counts": sorted(truth.values())}
    for b in budgets:
        right = 0
        for j in range(N_SUPPLIERS):
            s = f"s{j:02d}"
            ctx = retriever(expand_query([s, "supplier"], SYN), b // size, allowed={"public"}, latest=True)
            seen = {c["toks"][i] for c in ctx for i in range(len(c["toks"]) - 3)
                    if c["toks"][i + 1] in SYN["supplier"] and c["toks"][i + 2] == "is" and c["toks"][i + 3] == s}
            right += len(seen) == truth[s]
        out[b] = right / N_SUPPLIERS
    table = extract_table(kb)
    out["table"] = sum(sum(r.get("supplier") == f"s{j:02d}" for r in table.values()) == truth[f"s{j:02d}"]
                       for j in range(N_SUPPLIERS)) / N_SUPPLIERS
    return out


# ---------------------------------------------- failure analysis
def failure_analysis(kb: KnowledgeBase, size: int, overlap: int, budget: int, rewrite: bool, latest: bool,
                     abstain: bool, n_missing: int = 100) -> Counter:
    """Attribute every question to one outcome. Missing-content questions ask for an attribute no document states
    ("battery"); the right outcome for them is to abstain."""
    store = kb.store(size, overlap)
    retriever, k = Retriever(store), max(1, budget // size)
    prior = {a: Counter(kb.truth[f"p{i:03d}"][a] for i in range(N_PRODUCTS)).most_common(1)[0][0]
             for a in ("warranty", "returns")}
    prior["battery"] = "12"
    SYN.setdefault("battery", ["battery", "cell", "charge"])
    rng = random.Random(4)
    qs = questions(kb) + [{"entity": f"p{rng.randrange(N_PRODUCTS):03d}", "attribute": "battery",
                           "query": None, "answer": None} for _ in range(n_missing)]
    out = Counter()
    for q in qs:
        if q["query"] is None:
            q["query"] = [q["entity"], rng.choice(SYN["battery"])]
        fb = None if abstain else prior[q["attribute"]]
        value, cited, ctx = answer(q, retriever, k, rewrite=rewrite, latest=latest, allowed={"public"}, fallback=fb)
        if q["answer"] is None:
            out["missing: abstained" if value is None else "missing: answered anyway"] += 1
            continue
        if value == q["answer"] and cited is not None:
            out["correct"] += 1
            continue
        intact = [c for c in store if c["group"] == "public" and c["version"] == c["latest"]
                  and has_fact(c["toks"], q["entity"], q["attribute"], q["answer"])]
        if cited is not None:
            out["stale version"] += 1
        elif not intact:
            out["fact split by chunking"] += 1
        else:
            out["missed by retrieval"] += 1
    return out
