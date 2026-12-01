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


# ================================================ [A] exercises
import random
from itertools import product


# ---------------------------------------------- search:a1  goal test at generation time in UCS / A*
def astar_early_goal(start, is_goal, successors, h=lambda s: 0):
    """The bug of the exercise: A* (UCS when h = 0) that returns as soon as a goal state is *generated*
    instead of when it is popped. Same data structures as search.astar."""
    if is_goal(start):
        return [start], 0, 0
    g, parent = {start: 0}, {start: None}
    frontier, done, tie = [(h(start), 0, start)], set(), 0
    while frontier:
        _, _, s = heapq.heappop(frontier)
        if s in done:
            continue
        done.add(s)
        for t, cost in successors(s):
            if t not in done and g[s] + cost < g.get(t, math.inf):
                g[t], parent[t] = g[s] + cost, s
                if is_goal(t):                      # the bug: a cheaper route to t may still be in the queue
                    return search.path_to(t, parent), g[t], len(done)
                tie += 1
                heapq.heappush(frontier, (g[t] + h(t), tie, t))
    return None, math.inf, len(done)


UCS_GRAPH = {"S": [("A", 1), ("B", 5)], "A": [("G", 10)], "B": [("G", 1)], "G": []}


def leave_cost_successors(grid):
    """Like search.grid_successors but a move costs the cell it *leaves* (an edge cost that depends on where you come from)."""
    base = search.grid_successors(grid)
    return lambda p: [(q, grid[p[0]][p[1]]) for q, _ in base(p)]


def early_goal_a1(trials: int = 200, n: int = 30, seed: int = 0) -> dict:
    """The chapter's graph (S, A, B, G) with the right and the buggy search; then, on `trials` random warehouse floors
    (search.terrain_grid, seeds seed..seed+trials-1), how many solvable floors get a different cost from the buggy search:
    (corner) the chapter's problem, corner to corner, a move costs the cell it enters; (leave) the same floors with a move
    costing the cell it leaves; (row) a move costs the cell it enters but any cell of the last row is a goal."""
    succ = lambda s: UCS_GRAPH[s]
    goal = lambda s: s == "G"
    good, bad = search.astar("S", goal, succ)[:2], astar_early_goal("S", goal, succ)[:2]
    out = {"graph_correct": good[1], "graph_buggy": bad[1], "graph_path_buggy": bad[0], "graph_path_correct": good[0]}
    for label in ("corner", "leave", "row"):
        solvable = diff_ucs = diff_astar = 0
        excess = []
        for s in range(seed, seed + trials):
            grid = search.terrain_grid(n, seed=s)
            start, end = (0, 0), (n - 1, n - 1)
            sc = leave_cost_successors(grid) if label == "leave" else search.grid_successors(grid)
            if label == "row":
                isg = lambda p: p[0] == n - 1
                hh = lambda p: n - 1 - p[0]
            else:
                isg = lambda p: p == end
                hh = lambda p: abs(p[0] - end[0]) + abs(p[1] - end[1])
            path, cost, _ = search.astar(start, isg, sc)
            if path is None:
                continue
            solvable += 1
            _, bu, _ = astar_early_goal(start, isg, sc)
            _, ba, _ = astar_early_goal(start, isg, sc, hh)
            diff_ucs += bu != cost
            diff_astar += ba != cost
            excess.append((bu - cost) / cost)
        out[label] = {"solvable": solvable, "diff_ucs": diff_ucs, "diff_astar": diff_astar,
                      "mean_excess": sum(excess) / len(excess), "max_excess": max(excess)}
    return out


# ---------------------------------------------- search:a2  an admissible heuristic that knows the shelves
def unit_distance_to(grid, goal) -> dict:
    """Exact distance to `goal` when every free cell costs 1 (BFS from the goal; the grid is undirected)."""
    from collections import deque
    dist, queue = {goal: 0}, deque([goal])
    succ = search.grid_successors(grid)
    while queue:
        p = queue.popleft()
        for q, _ in succ(p):
            if q not in dist:
                dist[q] = dist[p] + 1
                queue.append(q)
    return dist


def true_distance_to(grid, goal) -> dict:
    """Exact cost to reach `goal` from every cell (Dijkstra from the goal; entering cell q costs grid[q], so the cost of
    p -> q is paid at q and the reverse graph has weights grid[p])."""
    dist, queue = {goal: 0}, [(0, goal)]
    succ = search.grid_successors(grid)
    while queue:
        d, q = heapq.heappop(queue)
        if d > dist[q]:
            continue
        for p, _ in succ(q):
            if d + grid[q[0]][q[1]] < dist.get(p, math.inf):
                dist[p] = d + grid[q[0]][q[1]]
                heapq.heappush(queue, (dist[p], p))
    return dist


def corner_landmarks(grid):
    """The free cells nearest to the top-right and bottom-left corners."""
    n = len(grid)
    cells = [(r, c) for r in range(n) for c in range(n) if grid[r][c] is not None]
    return [min(cells, key=lambda p: abs(p[0] - r0) + abs(p[1] - c0)) for r0, c0 in ((0, n - 1), (n - 1, 0))]


def heuristic_a2(trials: int = 50, n: int = 30, seed: int = 0) -> dict:
    """UCS and A* with four heuristics (Manhattan; unit-cost distance with the shelves; the same combined with two corner
    landmarks; the 3 x 3 block abstraction) on the chapter's floor (seed 3) and on `trials` random floors: expanded cells,
    and checks of admissibility and equal cost against the exact distances."""
    def run(grid):
        end = (len(grid) - 1,) * 2
        isg = lambda p: p == end
        succ = search.grid_successors(grid)
        man = lambda p: abs(p[0] - end[0]) + abs(p[1] - end[1])
        unit = unit_distance_to(grid, end)
        coarse = coarse_distance_to(grid, end, 3)
        alt = landmark_heuristic(grid, end, corner_landmarks(grid))
        hs = {"ucs": lambda p: 0, "manhattan": man, "unit": lambda p: unit.get(p, math.inf),
              "landmark": alt, "coarse": lambda p: coarse.get(p, math.inf)}
        r = {}
        for name, h in hs.items():
            path, cost, exp = search.astar((0, 0), isg, succ, h)
            r[name], r[name + "_cost"] = exp, cost
        true = true_distance_to(grid, end)
        r["admissible"] = all(h(p) <= true[p] for h in hs.values() for p in true)
        return r
    chapter = run(search.terrain_grid())
    rows = []
    for s in range(seed, seed + trials):
        grid = search.terrain_grid(n, seed=s)
        if search.astar((0, 0), lambda p: p == (n - 1, n - 1), search.grid_successors(grid))[0] is not None:
            rows.append(run(grid))
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    names = ("ucs", "manhattan", "unit", "landmark", "coarse")
    return {"chapter": chapter, "solvable": len(rows), **{"mean_" + k: mean(k) for k in names},
            "all_admissible": all(r["admissible"] for r in rows),
            "same_cost": all(len({r[k + "_cost"] for k in names}) == 1 for r in rows)}


# ---------------------------------------------- search:a3  a CSP for 12 meetings, 3 rooms and 5 slots
ROOM_CAP = (3, 4, 6)
N_SLOTS = 5


def make_meetings(n: int = 12, people: int = 16, seed: int = 0) -> dict:
    """`n` meetings with 2--5 attendees drawn from `people` people."""
    rng = random.Random(seed)
    return {m: frozenset(rng.sample(range(people), rng.randint(2, 5))) for m in range(n)}


def meeting_csp(meetings: dict):
    """Variables = meetings, values = (slot, room). Consistent: the room is big enough, and no other meeting in the same
    slot shares a room or an attendee."""
    def consistent(var, val, assign):
        slot, room = val
        if len(meetings[var]) > ROOM_CAP[room]:
            return False
        for other, (s2, r2) in assign.items():
            if other != var and s2 == slot and (r2 == room or meetings[var] & meetings[other]):
                return False
        return True
    domains = {m: [(s, r) for s in range(N_SLOTS) for r in range(len(ROOM_CAP))] for m in meetings}
    return domains, consistent


def valid_schedule(meetings: dict, sol: dict) -> bool:
    """Independent check of a schedule: every meeting placed, room capacity, one meeting per (slot, room), no attendee twice
    in a slot."""
    if sol is None or set(sol) != set(meetings):
        return False
    if any(len(meetings[m]) > ROOM_CAP[r] for m, (s, r) in sol.items()):
        return False
    if len(set(sol.values())) != len(sol):
        return False
    for s in range(N_SLOTS):
        att = [p for m, (s2, _) in sol.items() if s2 == s for p in meetings[m]]
        if len(att) != len(set(att)):
            return False
    return True


class _Budget(Exception):
    pass


def meeting_checks(seed: int = 0, forward: bool = True, budget: int = 3_000_000) -> dict:
    """Backtracking with the chapter's `search.backtrack`, counting calls to the constraint function; stops with
    checks = None if the count passes `budget`."""
    meetings = make_meetings(seed=seed)
    domains, consistent = meeting_csp(meetings)
    counter = search.Counter(consistent)

    def capped(*a):
        if counter.calls >= budget:
            raise _Budget
        return counter(*a)
    try:
        sol = search.backtrack({}, domains, capped, forward=forward)
    except _Budget:
        return {"checks": None, "ok": False, "solved": None}
    return {"checks": counter.calls, "ok": valid_schedule(meetings, sol), "solved": sol is not None}


def meeting_a3(seeds=range(15)) -> dict:
    """Over several random instances: solvable or not, and the constraint checks with and without forward checking."""
    rows = []
    for s in seeds:
        a, b = meeting_checks(s, True), meeting_checks(s, False)
        rows.append({"seed": s, "fc": a["checks"], "plain": b["checks"], "solved": a["solved"], "plain_solved": b["solved"],
                     "ok": (not a["solved"]) or (a["ok"] and b["ok"])})
    return {"rows": rows}


# ---------------------------------------------- knowledge-reasoning:a1  a decision table after three edits
def first_hit(rules, s, inc):
    """Decision of the FIRST hit policy: the first rule, in list order, whose box contains (score, income)."""
    for r in rules:
        if r[1] <= s <= r[2] and r[3] <= inc <= r[4]:
            return r[0]
    return None


def dmn_a1() -> dict:
    """Test the four hypotheses on the chapter's loan table (logic.LOAN_RULES): gaps and overlaps on the chapter's grid and
    on the full grid (every integer score and income); inputs whose FIRST decision depends on rule order; the effect of
    coding a lower bound with > instead of >=; and a repaired table."""
    full = dict(scores=range(300, 851), incomes=range(0, 101))
    rules = logic.LOAN_RULES
    coarse, fine = logic.decision_table_check(rules), logic.decision_table_check(rules, **full)
    overl = [(s, i) for s in full["scores"] for i in full["incomes"]
             if sum(r[1] <= s <= r[2] and r[3] <= i <= r[4] for r in rules) > 1]
    swapped = [rules[0], rules[1], rules[5], rules[3], rules[4], rules[2]]     # R6 listed before R3
    order_dep = sum(first_hit(rules, s, i) != first_hit(swapped, s, i) for s, i in overl)
    strict = [(r[0], r[1] + 1 if r[0] in ("R2 xét duyệt tay", "R3 lãi suất cao", "R4 lãi suất chuẩn", "R5 lãi suất ưu đãi",
                                          "R6 lãi suất chuẩn") else r[1]) + r[2:] for r in rules]
    strict = [(r[0], r[1], r[2], r[3], r[4]) for r in strict]
    st = logic.decision_table_check(strict, **full)
    fixed = rules[:5] + [("R6 lãi suất chuẩn", 740, 850, 0, 24)]
    fx = logic.decision_table_check(fixed, **full)
    return {"coarse": coarse, "fine": fine, "overlap_inputs": len(overl), "order_dependent": order_dep,
            "first_run": first_hit(rules, 735, 10), "second_run": first_hit(swapped, 735, 10),
            "strict_gaps": st["gaps"], "strict_overlaps": st["overlaps"],
            "fixed_gaps": fx["gaps"], "fixed_overlaps": fx["overlaps"], "inputs_full": fine["inputs"]}


# ---------------------------------------------- knowledge-reasoning:a2  the phase transition at larger n
def sat_threshold(ns=(80, 100), ratios=(4.1, 4.2, 4.3, 4.4), instances: int = 20, seed: int = 0) -> dict:
    """logic.sat_phase on larger formulas and finer ratios, with the binomial standard error of every cell and the
    ratio where the linearly interpolated share of satisfiable formulas crosses 1/2 (None if it does not cross)."""
    table = logic.sat_phase(ns=ns, ratios=ratios, instances=instances, seed=seed)
    out = {"cells": {}, "cross": {}}
    for n in ns:
        pts = [(r, table[(n, r)]["p_sat"]) for r in ratios]
        for r, p in pts:
            out["cells"][(n, r)] = {"p_sat": p, "se": math.sqrt(p * (1 - p) / instances),
                                    "median_calls": table[(n, r)]["median_calls"]}
        cross = None
        for (r0, p0), (r1, p1) in zip(pts, pts[1:]):
            if p0 >= 0.5 > p1:
                cross = r0 + (p0 - 0.5) / (p0 - p1) * (r1 - r0)
                break
        out["cross"][n] = cross
    return out


# ---------------------------------------------- knowledge-reasoning:a3  a product knowledge graph
def make_catalog(n_products: int = 50, seed: int = 0) -> list:
    """A catalog: 10 laptops (4 from maker H, 6 from maker K) and n_products - 10 accessories of four leaf classes, with
    compatibleWith edges (accessory -> laptop) and substituteFor edges inside a class."""
    rng = random.Random(seed)
    triples = [("Laptop", "subClassOf", "Máy tính"), ("Máy tính", "subClassOf", "Điện tử"), ("Phụ kiện", "subClassOf", "Điện tử")]
    leaves = ("Sạc", "Chuột", "Tai nghe", "Túi")
    triples += [(c, "subClassOf", "Phụ kiện") for c in leaves]
    laptops = [f"L{i}" for i in range(10)]
    for i, l in enumerate(laptops):
        triples += [(l, "type", "Laptop"), (l, "madeBy", "H" if i < 4 else "K")]
    accessories = []
    for j in range(n_products - 10):
        a, c = f"A{j}", leaves[j % 4]
        accessories.append((a, c))
        triples.append((a, "type", c))
        triples += [(a, "compatibleWith", l) for l in laptops if rng.random() < (0.75 if c == "Sạc" else 0.45)]
    for c in leaves:
        members = [a for a, k in accessories if k == c]
        triples += [(a, "substituteFor", b) for a, b in zip(members, members[1:])]
    return triples


def catalog_closure(triples):
    """rdfs closure (logic.rdfs_closure) plus substituteFor as a symmetric and transitive relation."""
    closed, rounds = logic.rdfs_closure(triples)
    sub = {(a, b) for a, p, b in closed if p == "substituteFor"}
    sub |= {(b, a) for a, b in sub}
    while True:
        new = {(a, d) for a, b in sub for c, d in sub if b == c and a != d} - sub
        if not new:
            break
        sub |= new
    return closed | {(a, "substituteFor", b) for a, b in sub}, rounds


def accessories_for_all(graph, maker: str) -> list:
    """Accessories (type Phụ kiện, after inference) compatible with EVERY laptop of `maker`: the set difference of
    'all laptops of the maker' and 'laptops this accessory is compatible with' must be empty."""
    laptops = {b["?l"] for b in logic.match(graph, [("?l", "type", "Laptop"), ("?l", "madeBy", maker)])}
    out = []
    for b in logic.match(graph, [("?a", "type", "Phụ kiện")]):
        ok = {c["?l"] for c in logic.match(graph, [(b["?a"], "compatibleWith", "?l")])}
        if laptops <= ok:
            out.append(b["?a"])
    return sorted(out)


def catalog_a3(seed: int = 0) -> dict:
    """Sizes and answers for the catalog; both ways of answering must agree."""
    g = make_catalog(seed=seed)
    closed, rounds = catalog_closure(g)
    on_demand = accessories_for_all(catalog_closure(g)[0], "H")
    pre = accessories_for_all(closed, "H")
    raw = accessories_for_all(g, "H")          # no inference: 'type Phụ kiện' matches nothing
    # independent check by direct set operations
    laptops_h = {s for s, p, o in g if p == "madeBy" and o == "H"}
    leaf = {s for s, p, o in g if p == "type" and o in ("Sạc", "Chuột", "Tai nghe", "Túi")}
    direct = sorted(a for a in leaf if laptops_h <= {o for s, p, o in g if s == a and p == "compatibleWith"})
    return {"asserted": len(g), "closed": len(closed), "inferred": len(closed) - len(g), "rounds": rounds,
            "answer": pre, "on_demand": on_demand, "raw": raw, "direct": direct,
            "products": len({s for s, p, o in g if p == "type"})}


# ---------------------------------------------- probabilistic-reasoning:a1  "U and D are independent" given A
def explaining_away_a1(n: int = 2_000_000, seed: int = 0) -> dict:
    """Exact and simulated P(u), P(u | d), P(u | a), P(u | a, d) of the incident network, the error of using P(u | a) for
    P(u | a, d), and the strength of the dependence of U on D inside the alarm cases."""
    chk = PR.independence_checks(n, seed)
    ex = chk["exact"]
    rng = __import__("numpy").random.default_rng(seed)
    S = PR.forward_samples(n, rng)
    U, D, A = S["U"], S["D"], S["A"]
    a = A == 1
    # lift = P(u, d | a) / (P(u | a) P(d | a)): 1 under conditional independence
    lift = float((U[a] * D[a]).mean() / (U[a].mean() * D[a].mean()))
    return {"exact": ex, "sim": chk["sim"], "abs_error": ex["U|A"] - ex["U|A,D"], "ratio": ex["U|A"] / ex["U|A,D"],
            "marginal_gap": abs(ex["U"] - ex["U|D"]), "lift_given_a": lift, "alarms": int(a.sum())}


# ---------------------------------------------- probabilistic-reasoning:a2  elimination order on a star network
def star_net(n: int, p_c: float = 0.3, p1: float = 0.8, p0: float = 0.2) -> dict:
    """C is the parent of n binary leaves L1..Ln: P(c) = p_c, P(l | c) = p1, P(l | not c) = p0."""
    net = {"C": ((), {(): p_c})}
    for i in range(1, n + 1):
        net[f"L{i}"] = (("C",), {(1,): p1, (0,): p0})
    return net


def star_elimination(sizes=(5, 10, 15)) -> list:
    """Multiplications (PR.variable_elimination) to get P(L1 = 1) with C eliminated first and with the other leaves
    eliminated first, the largest factor created, and the closed form of each count."""
    rows = []
    for n in sizes:
        net = star_net(n)
        leaves = [f"L{i}" for i in range(2, n + 1)]
        pc, mc = PR.variable_elimination(net, "L1", {}, ["C"] + leaves)
        pl, ml = PR.variable_elimination(net, "L1", {}, leaves + ["C"])
        pe, _ = PR.enumerate_query(net, "L1", {}) if n <= 10 else (None, None)
        rows.append({"n": n, "c_first": mc, "leaves_first": ml, "p_c_first": pc, "p_leaves_first": pl, "p_enum": pe,
                     "closed_c_first": 2 ** (n + 2) - 4, "closed_leaves_first": 4 * n,
                     "table_c_first": 2 ** n, "table_leaves_first": 2})
    return rows


# ---------------------------------------------- probabilistic-reasoning:a3  estimating an HMM from the true states
def estimate_hmm(states, obs, alpha: float = 0.0):
    """Frequency estimates of T and E from a run with known hidden states; `alpha` is an additive pseudo-count."""
    import numpy as np
    T = np.full((3, 3), alpha)
    E = np.full((3, 3), alpha)
    for a, b in zip(states[:-1], states[1:]):
        T[a, b] += 1
    for s, o in zip(states, obs):
        E[s, o] += 1
    return T / T.sum(1, keepdims=True), E / E.sum(1, keepdims=True)


def hmm_estimation_a3(train: int = 1000, test: int = 100_000, seed: int = 0, train_seeds=range(10)) -> dict:
    """Viterbi accuracy on a `test`-hour run with the true model, and with models estimated from `train` hours of known states
    (10 different training runs; additive pseudo-count 0 and 0.5), and the estimation error of T and E."""
    import numpy as np
    s_test, o_test = PR.simulate_hmm(test, seed=seed)         # the chapter's run: PR.hmm_experiment(test, seed)
    true_acc = float((np.array(PR.viterbi(PR.PI0, PR.T_RUN, PR.EMIT, o_test)) == s_test).mean())
    rows = []
    for k in train_seeds:
        s, o = PR.simulate_hmm(train, seed=seed + 1 + k)
        row = {"seed": k, "visits": np.bincount(s, minlength=3).tolist()}
        for alpha in (0.0, 0.5):
            T, E = estimate_hmm(s, o, alpha)
            with np.errstate(divide="ignore", invalid="ignore"):
                path = np.array(PR.viterbi(PR.PI0, T, E, o_test))
            row[alpha] = {"acc": float((path == s_test).mean()), "T_err": float(np.abs(T - PR.T_RUN).max()),
                          "E_err": float(np.abs(E - PR.EMIT).max())}
        rows.append(row)
    return {"true_acc": true_acc, "rows": rows}


def coarse_distance_to(grid, goal, block: int) -> dict:
    """Abstraction heuristic: cells are grouped into block x block squares; an abstract move to a neighbouring square costs the
    cheapest cell that can be entered across that border, and staying in a square costs 0. The shortest abstract distance from
    a cell's square to the goal's square never exceeds the true cost (each true step maps to an abstract step of at most its
    cost, or to a free stay)."""
    n = len(grid)
    sq = lambda p: (p[0] // block, p[1] // block)
    edge = {}
    for r in range(n):
        for c in range(n):
            if grid[r][c] is None:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n and grid[rr][cc] is not None and sq((rr, cc)) != sq((r, c)):
                    key = (sq((r, c)), sq((rr, cc)))                   # move from the square of (r, c) into (rr, cc)
                    edge[key] = min(edge.get(key, math.inf), grid[rr][cc])
    nbr = {}
    for (a, b), w in edge.items():
        nbr.setdefault(b, []).append((a, w))                          # reversed, to run Dijkstra from the goal's square
    start = sq(goal)
    dist, queue = {start: 0}, [(0, start)]
    while queue:
        d, b = heapq.heappop(queue)
        if d > dist[b]:
            continue
        for a, w in nbr.get(b, ()):
            if d + w < dist.get(a, math.inf):
                dist[a] = d + w
                heapq.heappush(queue, (dist[a], a))
    return {(r, c): dist.get(sq((r, c)), math.inf) for r in range(n) for c in range(n) if grid[r][c] is not None}


def dijkstra_from(grid, source) -> dict:
    """Exact cost to reach every cell from `source` (entering a cell costs its value)."""
    dist, queue = {source: 0}, [(0, source)]
    succ = search.grid_successors(grid)
    while queue:
        d, p = heapq.heappop(queue)
        if d > dist[p]:
            continue
        for q, w in succ(p):
            if d + w < dist.get(q, math.inf):
                dist[q] = d + w
                heapq.heappush(queue, (dist[q], q))
    return dist


def landmark_heuristic(grid, goal, landmarks):
    """ALT heuristic: with exact distances to and from each landmark L, the triangle inequality gives
    d(p, goal) >= d(p, L) - d(goal, L) and d(p, goal) >= d(L, goal) - d(L, p). Take the maximum over landmarks, the unit-cost
    distance and 0: admissible, and consistent because every term is."""
    unit = unit_distance_to(grid, goal)
    to_l = [true_distance_to(grid, l) for l in landmarks]          # d(p, L)
    from_l = [dijkstra_from(grid, l) for l in landmarks]            # d(L, p)

    def h(p):
        best = unit.get(p, math.inf)
        if best == math.inf:
            return math.inf
        for tl, fl in zip(to_l, from_l):
            if p in tl and goal in tl and p in fl and goal in fl:
                best = max(best, tl[p] - tl[goal], fl[goal] - fl[p])
        return best
    return h
