"""Worked answers to the [C] exercises of the part "Classical AI" (Appendix E).

Each function reproduces the numbers printed in book/appendices/solutions/classical-ai/{vi,en}.tex and reuses the
chapter modules (search, logic, prob_reasoning) wherever the exercise asks for the chapter's own method.
"""
import heapq
import math

from aiguide import logic, prob_reasoning as PR, search


# ---------------------------------------------- search:c1  parity of the 8-puzzle
def inversions(state) -> int:
    """Pairs of numbered tiles read row by row in which the larger tile comes first (the blank 0 is skipped)."""
    tiles = [v for v in state if v]
    return sum(1 for i in range(len(tiles)) for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])


# ---------------------------------------------- search:c2  A* by hand on the grid without the shelf at (1, 1)
GRID_NO_11 = ["S...",
              "#..#",
              "....",
              "G#.."]


def astar_trace(rows=GRID_NO_11) -> dict:
    """A* with the Manhattan heuristic on a unit-cost grid, same tie-breaking as search.example_trace (first pushed,
    first popped among equal f). Returns the expansion order as (cell, g, h, f), the path and its cost, and the
    entries still in the frontier when the goal is popped."""
    cells = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
    start = next(p for p, ch in cells.items() if ch == "S")
    goal = next(p for p, ch in cells.items() if ch == "G")
    grid = [[None if ch == "#" else 1 for ch in row] for row in rows]
    succ = search.grid_successors(grid)
    h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    g, parent = {start: 0}, {start: None}
    frontier, done, order, tie = [(h(start), 0, start)], set(), [], 0
    while frontier:
        _, _, s = heapq.heappop(frontier)
        if s in done:
            continue
        order.append((s, g[s], h(s), g[s] + h(s)))
        if s == goal:
            break
        done.add(s)
        for t, cost in succ(s):
            if t not in done and g[s] + cost < g.get(t, math.inf):
                g[t], parent[t], tie = g[s] + cost, s, tie + 1
                heapq.heappush(frontier, (g[t] + h(t), tie, t))
    left = sorted({(t, f) for f, _, t in frontier if t not in done and t != goal})
    return {"order": order, "path": search.path_to(goal, parent), "cost": g[goal], "frontier": left}


# ---------------------------------------------- search:c3  alpha-beta on a depth-2 tree
def alphabeta_leaves(leaves) -> dict:
    """MAX root over MIN nodes; leaves visited left to right. Same procedure as search.worked_tree, for any leaves."""
    seen, alpha, best = [], -math.inf, -math.inf
    for group in leaves:
        v = math.inf
        for x in group:
            seen.append(x)
            v = min(v, x)
            if v <= alpha:
                break
        best = max(best, v)
        alpha = max(alpha, best)
    return {"value": best, "evaluated": seen, "minimax": max(min(g) for g in leaves)}


# ---------------------------------------------- knowledge-reasoning:c1  truth table
KB_C1 = ("and", ("and", ("or", "P", "Q"), ("implies", "P", "R")), ("implies", "Q", "R"))


def truth_table_c1() -> dict:
    import itertools
    syms = ["P", "Q", "R"]
    models = [r for r in itertools.product([False, True], repeat=3) if logic.pl_true(KB_C1, dict(zip(syms, r)))]
    return {"models": models, "entails_R": logic.tt_entails(KB_C1, "R", syms),
            "entails_P": logic.tt_entails(KB_C1, "P", syms)}


# ---------------------------------------------- knowledge-reasoning:c2  unification
def unification_c2() -> dict:
    return {"a": logic.unify(("Cha", "?x", "An"), ("Cha", "Bình", "?y"), {}),
            "b": logic.unify(("Cha", "?x", "?x"), ("Cha", "Bình", "An"), {}),
            "c": logic.unify(("P", "?x", ("f", "?y")), ("P", ("g", "?z"), ("f", ("g", "?z"))), {})}


# ---------------------------------------------- knowledge-reasoning:c3  forward chaining traced
RULES_C3 = [(("A", "B"), "C"), (("C",), "D"), (("B", "D"), "E"), (("E",), "A")]


def forward_chain_trace(rules=RULES_C3, facts=("A", "B")) -> dict:
    """The agenda algorithm of logic.forward_chain (the agenda is a list and pop() takes its last element), recording
    the symbol taken and the rule counters after each step."""
    count = [len(p) for p, _ in rules]
    uses = {}
    for i, (p, _) in enumerate(rules):
        for s in p:
            uses.setdefault(s, []).append(i)
    agenda, inferred, steps, decrements = list(facts), set(), [], 0
    while agenda:
        s = agenda.pop()
        if s in inferred:
            steps.append((s, tuple(count), "skip"))
            continue
        inferred.add(s)
        for i in uses.get(s, []):
            decrements += 1
            count[i] -= 1
            if count[i] == 0:
                agenda.append(rules[i][1])
        steps.append((s, tuple(count), "new"))
    return {"initial": tuple(len(p) for p, _ in rules), "steps": steps, "decrements": decrements,
            "inferred": inferred}


# ---------------------------------------------- probabilistic-reasoning:c1  the latency alert
def latency_alert() -> dict:
    """P(l), P(d | l) and, for comparison, P(d | a) with the likelihood ratios of the two alerts."""
    pd = 0.02
    p_l_d, p_l_nd = 0.7, 0.01
    p_l = pd * p_l_d + (1 - pd) * p_l_nd
    p_f = PR.NET["U"][1][()] * 0.9 + (1 - PR.NET["U"][1][()]) * 0.05
    A = PR.NET["A"][1]
    p_a_d = p_f * A[(1, 1)] + (1 - p_f) * A[(0, 1)]
    p_a_nd = p_f * A[(1, 0)] + (1 - p_f) * A[(0, 0)]
    d_l, _ = PR.enumerate_query(PR.NET, "D", {"L": 1})
    d_a, _ = PR.enumerate_query(PR.NET, "D", {"A": 1})
    return {"p_l": p_l, "p_dl_joint": pd * p_l_d, "d_given_l": pd * p_l_d / p_l, "d_given_l_enum": d_l,
            "d_given_a": d_a, "p_f": p_f, "p_a_d": p_a_d, "p_a_nd": p_a_nd,
            "lr_l": p_l_d / p_l_nd, "lr_a": p_a_d / p_a_nd}


# ---------------------------------------------- probabilistic-reasoning:c2  one forward step
def forward_low_medium() -> dict:
    """Filtering from PI0 with readings 'low' (0) then 'medium' (1)."""
    a1u = PR.PI0 * PR.EMIT[:, 0]
    a1 = a1u / a1u.sum()
    pred = a1 @ PR.T_RUN
    a2u = pred * PR.EMIT[:, 1]
    return {"a1u": a1u.tolist(), "a1": a1.tolist(), "pred": pred.tolist(), "a2u": a2u.tolist(),
            "sum2": float(a2u.sum()), "a2": (a2u / a2u.sum()).tolist(),
            "forward": PR.forward(PR.PI0, PR.T_RUN, PR.EMIT, [0, 1]).tolist()}


# ---------------------------------------------- probabilistic-reasoning:c3  value of information at prior 0.5
def voi_at(prior: float = 0.5) -> dict:
    u = PR.UTIL
    eu = {a: prior * u1 + (1 - prior) * u0 for a, (u1, u0) in u.items()}
    pos = PR.SENS * prior + (1 - PR.SPEC) * (1 - prior)
    post_pos = PR.SENS * prior / pos
    post_neg = (1 - PR.SENS) * prior / (1 - pos)
    run_pos, run_neg = -40 * post_pos, -40 * post_neg
    eu_test = pos * max(-10, run_pos) + (1 - pos) * max(-10, run_neg)
    evpi, evsi = PR.value_of_information(prior, u, PR.SENS, PR.SPEC)
    return {"eu": eu, "perfect": prior * -10 + (1 - prior) * 0, "p_pos": pos, "post_pos": post_pos,
            "post_neg": post_neg, "run_pos": run_pos, "run_neg": run_neg, "eu_test": eu_test,
            "evpi": evpi, "evsi": evsi}


# ============================================== [N] exercises (Appendix E, advanced)
import random  # noqa: E402
# ---------------------------------------------- search:n1  consistency, admissibility and A* with a done set
INCONSISTENT_GRAPH = {"S": [("A", 1), ("B", 4)], "A": [("B", 1)], "B": [("G", 5)], "G": []}
INCONSISTENT_H = {"S": 0, "A": 5, "B": 0, "G": 0}          # admissible (h* = 7, 6, 5, 0) but h(A) > c(A, B) + h(B)


def inconsistent_astar() -> dict:
    succ = lambda s: INCONSISTENT_GRAPH[s]
    path, cost, _ = search.astar("S", lambda s: s == "G", succ, lambda s: INCONSISTENT_H[s])
    _, best, _ = search.astar("S", lambda s: s == "G", succ)
    return {"path": path, "cost": cost, "optimal": best}


def random_graph_astar(trials: int = 200, n: int = 30, seed: int = 0) -> dict:
    """Random directed graphs with positive costs; h = exact cost-to-go to the goal times a factor in [0, 1] (a consistent
    heuristic: h* is consistent and so is c h* for c <= 1). Counts trials where A* with the done set returns the
    optimal cost, and checks that f never decreases along the returned path."""
    rng = random.Random(seed)
    ok = mono = 0
    for _ in range(trials):
        edges = {i: [(j, rng.randint(1, 9)) for j in rng.sample(range(n), 4) if j != i] for i in range(n)}
        goal = n - 1
        # exact cost-to-go by Dijkstra on the reversed graph
        rev = {i: [] for i in range(n)}
        for i, es in edges.items():
            for j, c in es:
                rev[j].append((i, c))
        hstar, pq = {goal: 0}, [(0, goal)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > hstar.get(u, math.inf):
                continue
            for v, c in rev[u]:
                if d + c < hstar.get(v, math.inf):
                    hstar[v] = d + c
                    heapq.heappush(pq, (d + c, v))
        factor = rng.random()
        h = lambda s: factor * hstar.get(s, 0)
        path, cost, _ = search.astar(0, lambda s: s == goal, lambda s: edges[s], h)
        if cost == hstar.get(0, math.inf):
            ok += 1
        if path:
            g, fs = 0, [h(path[0])]
            for a, b in zip(path, path[1:]):
                g += dict(edges[a])[b]
                fs.append(g + h(b))
            mono += all(y >= x - 1e-12 for x, y in zip(fs, fs[1:]))
        else:
            mono += 1
    return {"trials": trials, "optimal": ok, "monotone": mono}


# ---------------------------------------------- search:n2  Bouton's theorem
def bouton_check(max_heaps=(1, 3, 5, 7)) -> dict:
    """Over every position with heaps bounded by max_heaps: from XOR != 0 some move reaches XOR 0, from XOR 0 every move
    gives XOR != 0, and the player to move wins (exhaustive game search) exactly when XOR != 0."""
    import functools
    import itertools

    @functools.lru_cache(maxsize=None)
    def wins(state):
        return any(not wins(t) for t in search.nim_moves(state))

    lemma1 = lemma2 = theorem = total = 0
    for hs in itertools.product(*(range(m + 1) for m in max_heaps)):
        s = tuple(sorted(hs))
        x = 0
        for h in s:
            x ^= h
        moves = search.nim_moves(s)
        total += 1
        if x:
            lemma1 += any(not search.nim_winning(t) for t in moves)
        else:
            lemma2 += all(search.nim_winning(t) for t in moves)
        theorem += wins(s) == (x != 0)
    return {"total": total, "lemma1": lemma1, "lemma2": lemma2, "theorem": theorem,
            "nonzero": sum(1 for hs in itertools.product(*(range(m + 1) for m in max_heaps))
                           if functools.reduce(lambda a, b: a ^ b, hs))}


# ---------------------------------------------- knowledge-reasoning:n1  forward chaining yields a model
def forward_chaining_model(kbs: int = 50, n_symbols: int = 12, seed: int = 5) -> dict:
    """On random Horn KBs: the set inferred by forward chaining satisfies every rule and fact (it is a model), and it
    equals the set of symbols true in every model of the KB (all 2^n assignments enumerated)."""
    rng = random.Random(seed)
    model_ok = equal = 0
    for _ in range(kbs):
        syms, rules, facts = logic.random_horn(n_symbols, 15, 3, rng)
        _, inferred, _ = logic.forward_chain(rules, facts, None)
        model_ok += all(f in inferred for f in facts) and all(h in inferred or not set(b) <= inferred for b, h in rules)
        idx = {x: i for i, x in enumerate(syms)}
        fmask = sum(1 << idx[f] for f in facts)
        rmask = [(sum(1 << idx[b] for b in body), 1 << idx[h]) for body, h in rules]
        entailed = (1 << len(syms)) - 1                   # intersection of all models, by enumeration
        for m in range(1 << len(syms)):
            if m & fmask == fmask and all(m & hb or m & bb != bb for bb, hb in rmask):
                entailed &= m
        equal += {x for x in syms if entailed >> idx[x] & 1} == set(inferred)
    return {"kbs": kbs, "model": model_ok, "equal": equal}


# ---------------------------------------------- knowledge-reasoning:n2  number of ancestor pairs
def ancestor_pairs(h: int) -> dict:
    return {"sum": sum(d * 2 ** d for d in range(h + 1)), "closed": (h - 1) * 2 ** (h + 1) + 2}


# ---------------------------------------------- probabilistic-reasoning:n1  asymptotics of the KL
def kl_asymptotics(sizes=(100, 1000, 10_000, 100_000, 1_000_000), reps: int = 2000, alpha: float = 0.5,
                   seed: int = 0) -> dict:
    """For the incident network's 32-cell joint distribution: mean KL(p || p_hat) of the smoothed frequency estimate
    (pseudo-count alpha per cell) over `reps` multinomial samples of each size, times 2N (tends to K - 1 = 31); and the
    number of cells with N p_i < 1."""
    import numpy as np
    rng = np.random.default_rng(seed)
    p = PR._true_joint()
    K = len(p)
    out = {}
    for N in sizes:
        c = rng.multinomial(N, p, size=reps)
        q = (c + alpha) / (N + K * alpha)
        kl = (p * np.log(p / q)).sum(1)
        out[N] = {"kl": float(kl.mean()), "2N_kl": float(2 * N * kl.mean()), "small_cells": int((N * p < 1).sum())}
    return {"K": K, "rows": out, "min_p": float(p.min())}


# ---------------------------------------------- probabilistic-reasoning:n2  discounted maintenance, infinite horizon
def discounted_maintenance(gamma: float = 0.95, maintain: float = 15.0, H: int = 2000) -> dict:
    """Discounted backward induction V_h = min_a [c + gamma P V_{h-1}] on the chapter's maintenance model with
    maintenance cost `maintain`. Returns V_H, the per-horizon policies of the first steps, the sup-norm gaps and the
    limit values of 'maintain when worn' in closed form."""
    import numpy as np
    C = [PR.C_ACT[0].copy(), PR.C_ACT[1].copy(), PR.C_ACT[2].copy()]
    C[1][:2] = maintain
    V, pols, Vs = np.zeros(3), [], []
    for _ in range(H):
        Q = np.array([C[a] + gamma * PR.P_ACT[a] @ V for a in range(3)])
        pols.append(Q.argmin(0).tolist())
        V = Q.min(0)
        Vs.append(V)
    VG = 0.1 * gamma * maintain / (1 - 0.9 * gamma - 0.1 * gamma ** 2)
    closed = [VG, maintain + gamma * VG, 60 + gamma * VG]
    gaps = [float(np.abs(v - V).max()) for v in Vs[:50]]
    return {"V": V.tolist(), "policies": pols[:6], "closed": closed, "gaps": gaps, "last_policy": pols[-1]}


def maintenance_threshold(gamma: float = 0.95) -> dict:
    """Largest maintenance cost m at which 'maintain when worn' is optimal:
    m (1 - 0.8 gamma) + gamma (1 - gamma) V_G(m) <= 5 + 12 gamma with V_G(m) = k m, k = 0.1 gamma / (1 - 0.9 gamma -
    0.1 gamma^2)."""
    k = 0.1 * gamma / (1 - 0.9 * gamma - 0.1 * gamma ** 2)
    coef = (1 - 0.8 * gamma) + gamma * (1 - gamma) * k
    return {"k": k, "coef": coef, "rhs": 5 + 12 * gamma, "m_star": (5 + 12 * gamma) / coef}
