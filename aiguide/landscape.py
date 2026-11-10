"""The landscape of artificial intelligence (chapter: The Landscape of Artificial Intelligence).

Every number has a known answer: the two-square vacuum world is a small Markov chain whose long-run performance is computed
exactly and compared with simulation; base rates, confidence intervals, doubling times and campaign profits are closed-form
calculations; learning curves use the digits data set bundled with scikit-learn; the book's reading paths and prerequisite
chains are computed from outline/book.outline, the single source of truth for the book's structure.
"""
import itertools
import math
import random
from pathlib import Path

OUTLINE = Path(__file__).resolve().parents[2] / "outline" / "book.outline"


# ---------------------------------------------- listings
def reflex_vacuum(percept):
    """A simple reflex agent: act on the current percept only."""
    location, dirty = percept
    if dirty:
        return "Suck"
    return "Right" if location == "A" else "Left"


def run_agent(agent, p_dirt=0.1, steps=100_000, seed=0):
    """Two squares A, B. Each step: the agent acts, then dirt
    appears on each clean square with probability p_dirt.
    Performance: mean number of clean squares per step."""
    rng = random.Random(seed)
    loc, dirt = "A", {"A": True, "B": True}
    clean_total = 0
    for _ in range(steps):
        action = agent((loc, dirt[loc]))
        if action == "Suck":
            dirt[loc] = False
        elif action in ("Left", "Right"):
            loc = "A" if action == "Left" else "B"
        for sq in dirt:
            if not dirt[sq] and rng.random() < p_dirt:
                dirt[sq] = True
        clean_total += (not dirt["A"]) + (not dirt["B"])
    return clean_total / steps


def ppv(sensitivity, specificity, prevalence):
    """Share of positive predictions that are truly positive."""
    tp = sensitivity * prevalence
    fp = (1 - specificity) * (1 - prevalence)
    return tp / (tp + fp)


# ---------------------------------------------- 1.2 agents: exact long-run performance
def random_vacuum_factory(seed=1):
    rng = random.Random(seed)
    return lambda percept: rng.choice(["Left", "Right", "Suck"])


def exact_performance(policy, p_dirt=0.1):
    """Stationary mean number of clean squares for a policy given as {percept: {action: probability}}, by solving the
    Markov chain on (location, dirt A, dirt B)."""
    import numpy as np
    states = list(itertools.product("AB", [False, True], [False, True]))
    idx = {s: i for i, s in enumerate(states)}
    P = np.zeros((8, 8))
    for (loc, da, db) in states:
        dirty_here = da if loc == "A" else db
        for action, pa in policy[(loc, dirty_here)].items():
            l2, a2, b2 = loc, da, db
            if action == "Suck":
                a2, b2 = (False, b2) if loc == "A" else (a2, False)
            elif action == "Left":
                l2 = "A"
            elif action == "Right":
                l2 = "B"
            for na in ([a2] if a2 else [False, True]):
                for nb in ([b2] if b2 else [False, True]):
                    pr = pa
                    if not a2:
                        pr *= p_dirt if na else 1 - p_dirt
                    if not b2:
                        pr *= p_dirt if nb else 1 - p_dirt
                    P[idx[(loc, da, db)], idx[(l2, na, nb)]] += pr
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi /= pi.sum()
    return float(sum(pi[idx[s]] * ((not s[1]) + (not s[2])) for s in states))


def agents_experiment(p_dirt: float = 0.1, steps: int = 200_000) -> dict:
    reflex = {(l, d): {reflex_vacuum((l, d)): 1.0} for l in "AB" for d in (False, True)}
    rnd = {(l, d): {"Left": 1 / 3, "Right": 1 / 3, "Suck": 1 / 3} for l in "AB" for d in (False, True)}
    idle = {(l, d): {"NoOp": 1.0} for l in "AB" for d in (False, True)}
    return {"reflex_exact": exact_performance(reflex, p_dirt), "reflex_sim": run_agent(reflex_vacuum, p_dirt, steps),
            "random_exact": exact_performance(rnd, p_dirt), "random_sim": run_agent(random_vacuum_factory(), p_dirt, steps),
            "idle_exact": exact_performance(idle, p_dirt)}


# ---------------------------------------------- 1.3 claims that call for caution
def benchmark_interval(acc: float = 0.90, n: int = 100, z: float = 1.96) -> dict:
    se = math.sqrt(acc * (1 - acc) / n)
    need = math.ceil(z * z * acc * (1 - acc) / 0.02 ** 2)
    return {"se": se, "half_width": z * se, "n_for_2pp": need}


# ---------------------------------------------- 2.2 compute growth
def implied_doubling_months(factor: float, months: float) -> float:
    """Doubling time implied by growing by `factor` over `months`."""
    return months * math.log(2) / math.log(factor)


def growth_factor(doubling_months: float, months: float) -> float:
    return 2 ** (months / doubling_months)


# ---------------------------------------------- 2.2 data and capacity: learning curves on digits
def learning_curves(sizes=(50, 100, 200, 500, 1000), seeds: int = 5) -> dict:
    """Test error on the scikit-learn digits data (8x8 images, 10 classes) by training size, for a linear model
    (logistic regression), k-nearest neighbors and a small neural network (one hidden layer of 128 units)."""
    import numpy as np
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    X, y = load_digits(return_X_y=True)
    out = {"n_total": len(X)}
    for name in ("logreg", "knn", "mlp"):
        out[name] = {}
    for n in sizes:
        errs = {"logreg": [], "knn": [], "mlp": []}
        for s in range(seeds):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
            Xtr, ytr = Xtr[:n], ytr[:n]
            sc = StandardScaler().fit(Xtr)
            A, B = sc.transform(Xtr), sc.transform(Xte)
            models = {"logreg": LogisticRegression(max_iter=2000), "knn": KNeighborsClassifier(3),
                      "mlp": MLPClassifier((128,), max_iter=2000, random_state=s)}
            for k, m in models.items():
                errs[k].append(np.mean(m.fit(A, ytr).predict(B) != yte))
        for k in errs:
            out[k][n] = float(np.mean(errs[k]))
    return out


# ---------------------------------------------- 4.1 from model to business value
def campaign_profit(customers: int = 10_000, contact_share: float = 0.10, precision: float = 0.30, base_rate: float = 0.10,
                    success: float = 0.25, value: float = 300.0, cost: float = 5.0) -> dict:
    """Expected profit of a retention campaign that contacts the top `contact_share` of customers ranked by a churn model
    (precision among contacted) against contacting the same number at random (precision = base rate)."""
    k = customers * contact_share
    model = k * (precision * success * value - cost)
    rnd = k * (base_rate * success * value - cost)
    return {"contacted": k, "model": model, "random": rnd, "break_even_precision": cost / (success * value)}


# ---------------------------------------------- 5. the structure of this book, read from the outline
def parse_outline(path=OUTLINE) -> dict:
    parts, chapters, paths = [], {}, {}
    part = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("PART "):
            part = line.split()[1]
            parts.append(part)
        elif line.startswith("CHAPTER "):
            slug = line.split()[1]
            cur = {"part": part, "pre": [], "level": None, "proj": []}
            chapters[slug] = cur
        elif line.startswith("@pre") and chapters:
            cur["pre"] = [s.strip() for s in line[4:].split(",") if s.strip()]
        elif line.startswith("@level") and chapters:
            cur["level"] = line.split()[1]
        elif line.startswith("@proj") and chapters:
            cur["proj"] = [s.strip() for s in line[5:].split(",") if s.strip()]
        elif line.startswith("PATH "):
            head, _, body = line[5:].partition("::")
            name = head.strip()
            members = body.partition("::")[2] if body.count("::") else body
            paths[name] = [m.strip() for m in members.split(",") if m.strip()]
    return {"parts": parts, "chapters": chapters, "paths": paths}


def expand_paths(o: dict) -> dict:
    out = {}
    for name, members in o["paths"].items():
        chs = []
        for m in members:
            if m.startswith("+"):
                chs += out[m[1:]]
            else:
                chs.append(m)
        out[name] = list(dict.fromkeys(chs))
    return out


def longest_chain(o: dict, within=None) -> tuple:
    """Longest prerequisite chain (number of chapters) among `within` (all chapters by default)."""
    chs = o["chapters"]
    keep = set(within or chs)
    pool = [c for c in chs if c in keep]          # outline order, so ties are broken deterministically
    memo = {}

    def depth(c):
        if c not in memo:
            pres = [p for p in chs[c]["pre"] if p in keep and p != c]
            memo[c] = 1 + max((depth(p) for p in pres), default=0)
        return memo[c]

    best = max(pool, key=depth)
    chain, c = [best], best
    while True:
        pres = [p for p in chs[c]["pre"] if p in keep and p != c]
        if not pres:
            break
        c = max(pres, key=depth)
        chain.append(c)
    return depth(best), chain[::-1]


def book_structure() -> dict:
    o = parse_outline()
    chs = o["chapters"]
    paths = expand_paths(o)
    closed = {name: all(p in set(m) for c in m for p in chs[c]["pre"] if p != c) for name, m in paths.items()}
    per_part = {p: sum(1 for c in chs.values() if c["part"] == p) for p in o["parts"]}
    levels = {lv: sum(1 for c in chs.values() if c["level"] == lv) for lv in ("core", "advanced", "elective")}
    projects = {}
    for c in chs.values():
        for pj in c["proj"]:
            projects[pj] = projects.get(pj, 0) + 1
    chain_all = longest_chain(o)
    return {"chapters": len(chs), "parts": len(o["parts"]), "per_part": per_part, "levels": levels,
            "path_sizes": {k: len(v) for k, v in paths.items()}, "paths_closed": closed,
            "chain_len": chain_all[0], "chain": chain_all[1],
            "chain_by_path": {k: longest_chain(o, v)[0] for k, v in paths.items()}, "projects": dict(sorted(projects.items()))}
