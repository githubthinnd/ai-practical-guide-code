"""Solving problems by searching (chapter: Solving Problems by Searching).

Every experiment has an exact answer to compare against: the 8-puzzle state space is enumerated completely by
breadth-first search, so every instance's optimal solution length is known; the traveling-salesman instances are
small enough for the Held-Karp dynamic program; the n-queens solution counts are found by exhaustive backtracking;
tic-tac-toe is solved completely by minimax; and Nim has Bouton's closed-form solution (a position is lost for the
player to move exactly when the XOR of the heap sizes is 0). Pure Python and numpy.
"""
import heapq
import itertools
import math
import random
from collections import deque


# ---------------------------------------------- listings
def bfs(start, is_goal, successors):
    """Breadth-first search: expand states in order of depth;
    the first goal reached has the fewest actions."""
    parent, frontier = {start: None}, deque([start])
    while frontier:
        s = frontier.popleft()
        if is_goal(s):
            return path_to(s, parent), len(parent)
        for t, _ in successors(s):
            if t not in parent:
                parent[t] = s
                frontier.append(t)
    return None, len(parent)


def astar(start, is_goal, successors, h=lambda s: 0, w=1.0):
    """A* (uniform-cost search when h = 0): expand the state
    with the smallest g + w h. Returns path, cost, expanded."""
    g, parent = {start: 0}, {start: None}
    frontier, done, tie = [(w * h(start), 0, start)], set(), 0
    while frontier:
        _, _, s = heapq.heappop(frontier)
        if s in done:
            continue                      # stale queue entry
        if is_goal(s):
            return path_to(s, parent), g[s], len(done)
        done.add(s)
        for t, cost in successors(s):
            if t not in done and g[s] + cost < g.get(t, math.inf):
                g[t], parent[t], tie = g[s] + cost, s, tie + 1
                heapq.heappush(frontier, (g[t] + w * h(t), tie, t))
    return None, math.inf, len(done)


def manhattan(state, goal_pos):
    """8-puzzle heuristic: sum over tiles of the grid distance
    to the tile's goal cell (the blank, 0, is not counted)."""
    total = 0
    for i, v in enumerate(state):
        if v:
            g = goal_pos[v]
            total += abs(i // 3 - g // 3) + abs(i % 3 - g % 3)
    return total


def two_opt(tour, dist):
    """Hill climbing on a tour: reverse a segment whenever that
    shortens the tour, until no reversal helps."""
    n, improved = len(tour), True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n if i else n - 1):
                a, b = tour[i], tour[i + 1]
                c, d = tour[j], tour[(j + 1) % n]
                old = dist[a][b] + dist[c][d]
                if dist[a][c] + dist[b][d] < old - 1e-12:
                    tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                    improved = True
    return tour


def backtrack(assign, domains, consistent, forward=True):
    """Backtracking for a CSP: give the variable with the fewest
    remaining values a value; with forward checking, prune the
    neighbors' domains and back up as soon as one is empty."""
    if len(assign) == len(domains):
        return dict(assign)
    var = min((v for v in domains if v not in assign),
              key=lambda v: len(domains[v]))
    for val in domains[var]:
        if consistent(var, val, assign):
            assign[var] = val
            pruned = prune(var, val, assign, domains, consistent) \
                if forward else {}
            if pruned is not None:
                r = backtrack(assign, domains, consistent, forward)
                if r:
                    return r
                restore(domains, pruned)
            del assign[var]
    return None


def alphabeta(state, game, alpha=-math.inf, beta=math.inf):
    """Minimax value with alpha-beta pruning; the player to move
    maximizes, values are from that player's view (negamax)."""
    if game.terminal(state):
        return game.utility(state)
    best = -math.inf
    for child in game.children(state):
        best = max(best, -alphabeta(child, game, -beta, -alpha))
        alpha = max(alpha, best)
        if alpha >= beta:
            break                         # opponent avoids this line
    return best


def ucb1(wins, visits, parent_visits, c=math.sqrt(2)):
    """UCB1 score used by MCTS to pick a child: average result
    plus an exploration bonus that shrinks with visits."""
    if visits == 0:
        return math.inf
    bonus = c * math.sqrt(math.log(parent_visits) / visits)
    return wins / visits + bonus


# ---------------------------------------------- helpers
def path_to(s, parent):
    out = []
    while s is not None:
        out.append(s)
        s = parent[s]
    return out[::-1]


def prune(var, val, assign, domains, consistent):
    """Forward checking: remove values of unassigned variables that conflict with var = val. Returns the removed
    values per variable, or None if some domain became empty (the removals are then undone)."""
    removed = {}
    for other in domains:
        if other in assign:
            continue
        bad = [x for x in domains[other] if not consistent(other, x, assign)]
        if bad:
            removed[other] = bad
            domains[other] = [x for x in domains[other] if x not in bad]
            if not domains[other]:
                restore(domains, removed)
                return None
    return removed


def restore(domains, removed):
    for v, vals in removed.items():
        domains[v] = domains[v] + vals


# ---------------------------------------------- 1-2. the 8-puzzle and uninformed search
GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
GOAL_POS = {v: i for i, v in enumerate(GOAL)}


def puzzle_moves(state):
    """Successors of an 8-puzzle state: slide a tile into the blank (each move costs 1)."""
    b = state.index(0)
    r, c = divmod(b, 3)
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < 3 and 0 <= cc < 3:
            j = rr * 3 + cc
            s = list(state)
            s[b], s[j] = s[j], s[b]
            out.append((tuple(s), 1))
    return out


def puzzle_layers() -> dict:
    """Breadth-first enumeration of every state reachable from the goal: state -> optimal distance to the goal (moves
    are reversible, so distance from the goal equals distance to it)."""
    dist, frontier = {GOAL: 0}, deque([GOAL])
    while frontier:
        s = frontier.popleft()
        for t, _ in puzzle_moves(s):
            if t not in dist:
                dist[t] = dist[s] + 1
                frontier.append(t)
    return dist


def misplaced(state) -> int:
    return sum(1 for i, v in enumerate(state) if v and v != GOAL[i])


def dfs_path_length(start, is_goal, successors, limit: int = 10 ** 6) -> int | None:
    """Iterative depth-first search (stack, visited set): number of moves on the first path found."""
    parent, stack = {start: None}, [start]
    while stack:
        s = stack.pop()
        if is_goal(s):
            return len(path_to(s, parent)) - 1
        for t, _ in reversed(successors(s)):
            if t not in parent:
                parent[t] = s
                stack.append(t)
        if len(parent) > limit:
            return None
    return None


def effective_branching(nodes: int, depth: int) -> float:
    """b* with N = b* + b*^2 + ... + b*^d (bisection)."""
    lo, hi = 1.0, float(nodes)
    for _ in range(200):
        mid = (lo + hi) / 2
        total = sum(mid ** k for k in range(1, depth + 1))
        lo, hi = (mid, hi) if total < nodes else (lo, mid)
    return lo


def astar_experiment(depth: int = 20, n: int = 100, seed: int = 0, layers: dict | None = None) -> dict:
    """n random 8-puzzle instances whose optimal solution has `depth` moves. Mean nodes expanded, mean solution cost
    and effective branching factor for uniform-cost search, misplaced tiles, Manhattan distance and weighted A*
    (2 x Manhattan, not admissible)."""
    layers = layers or puzzle_layers()
    pool = sorted(s for s, d in layers.items() if d == depth)
    rng = random.Random(seed)
    starts = rng.sample(pool, n)
    goal = lambda s: s == GOAL
    hs = {"ucs": (lambda s: 0, 1.0), "misplaced": (misplaced, 1.0),
          "manhattan": (lambda s: manhattan(s, GOAL_POS), 1.0), "weighted": (lambda s: manhattan(s, GOAL_POS), 2.0)}
    out = {}
    for name, (h, w) in hs.items():
        exp, cost = [], []
        for s in starts:
            _, c, e = astar(s, goal, puzzle_moves, h, w)
            exp.append(e)
            cost.append(c)
        mean = sum(exp) / n
        out[name] = {"expanded": mean, "cost": sum(cost) / n, "optimal_share": sum(c == depth for c in cost) / n,
                     "bstar": effective_branching(mean, depth)}
    return out


def uninformed_puzzle(depths=(8, 12, 16), n: int = 50, seed: int = 0, layers: dict | None = None) -> dict:
    """BFS states generated and DFS solution length on random instances of given optimal depth."""
    layers = layers or puzzle_layers()
    rng = random.Random(seed)
    out = {}
    for d in depths:
        pool = sorted(s for s, dd in layers.items() if dd == d)
        starts = rng.sample(pool, n)
        goal = lambda s: s == GOAL
        gen = [bfs(s, goal, puzzle_moves)[1] for s in starts]
        dfs = [dfs_path_length(s, goal, puzzle_moves) for s in starts]
        out[d] = {"bfs_generated": sum(gen) / n, "dfs_length": sum(dfs) / n}
    return out


# ---------------------------------------------- terrain grid: BFS versus UCS
def grid_successors(grid):
    """4-neighbor moves on a grid of costs (None = wall); entering a cell costs its value."""
    R, C = len(grid), len(grid[0])

    def succ(p):
        r, c = p
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < R and 0 <= cc < C and grid[rr][cc] is not None:
                out.append(((rr, cc), grid[rr][cc]))
        return out
    return succ


def path_cost(path, grid) -> int:
    return sum(grid[r][c] for r, c in path[1:])


def terrain_grid(n: int = 30, p_wall: float = 0.2, p_mud: float = 0.3, seed: int = 3):
    """A warehouse floor: aisles cost 1 per cell, congested cells cost 5, shelves are walls."""
    rng = random.Random(seed)
    g = [[None if rng.random() < p_wall else (5 if rng.random() < p_mud else 1) for _ in range(n)] for _ in range(n)]
    g[0][0] = g[n - 1][n - 1] = 1
    return g


def terrain_experiment(grid=None) -> dict:
    grid = grid or terrain_grid()
    n = len(grid)
    start, goal = (0, 0), (n - 1, n - 1)
    succ = grid_successors(grid)
    is_goal = lambda p: p == goal
    pb, gen = bfs(start, is_goal, succ)
    pu, cu, eu = astar(start, is_goal, succ)
    h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    pa, ca, ea = astar(start, is_goal, succ, h)
    return {"bfs_steps": len(pb) - 1, "bfs_cost": path_cost(pb, grid), "ucs_steps": len(pu) - 1, "ucs_cost": cu,
            "ucs_expanded": eu, "astar_cost": ca, "astar_expanded": ea}


# ---------------------------------------------- 3.2. worked example grid
EXAMPLE_GRID = ["S...",
                "##.#",
                "....",
                "G#.."]


def example_trace() -> dict:
    """A* on the 4 x 4 example grid (unit costs, Manhattan heuristic): order of expansion with g, h, f."""
    cells = {(r, c): ch for r, row in enumerate(EXAMPLE_GRID) for c, ch in enumerate(row)}
    start = next(p for p, ch in cells.items() if ch == "S")
    goal = next(p for p, ch in cells.items() if ch == "G")
    R, C = len(EXAMPLE_GRID), len(EXAMPLE_GRID[0])
    grid = [[None if EXAMPLE_GRID[r][c] == "#" else 1 for c in range(C)] for r in range(R)]
    succ = grid_successors(grid)
    h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    g, parent = {start: 0}, {start: None}
    frontier, done, order, tie = [(h(start), 0, start)], set(), [], 0
    while frontier:
        f, _, s = heapq.heappop(frontier)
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
    return {"order": order, "path": path_to(goal, parent), "cost": g[goal]}


# ---------------------------------------------- 4. local search on a delivery route (TSP)
def cities(n: int = 12, seed: int = 0):
    rng = random.Random(seed)
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    d = [[math.dist(a, b) for b in pts] for a in pts]
    return pts, d


def tour_length(tour, dist) -> float:
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


def held_karp(dist) -> float:
    """Exact shortest tour by dynamic programming over subsets: O(n^2 2^n)."""
    n = len(dist)
    best = {(1 << k, k): dist[0][k] for k in range(1, n)}
    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            bits = sum(1 << k for k in subset)
            for k in subset:
                prev = bits & ~(1 << k)
                best[(bits, k)] = min(best[(prev, m)] + dist[m][k] for m in subset if m != k)
    full = (1 << n) - 2
    return min(best[(full, k)] + dist[k][0] for k in range(1, n))


def anneal(dist, steps: int, t0: float, t1: float, rng: random.Random) -> list:
    """Simulated annealing with random segment reversals and a geometric temperature schedule t0 -> t1."""
    n = len(dist)
    tour = list(range(n))
    rng.shuffle(tour)
    cur = tour_length(tour, dist)
    best, best_len = tour[:], cur
    for k in range(steps):
        t = t0 * (t1 / t0) ** (k / steps)
        i, j = sorted(rng.sample(range(n), 2))
        cand = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
        L = tour_length(cand, dist)
        if L < cur or rng.random() < math.exp((cur - L) / t):
            tour, cur = cand, L
            if cur < best_len:
                best, best_len = tour[:], cur
    return best


def order_crossover(p1, p2, rng):
    n = len(p1)
    i, j = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[i:j + 1] = p1[i:j + 1]
    rest = [c for c in p2 if c not in child[i:j + 1]]
    for k in range(n):
        if child[k] is None:
            child[k] = rest.pop(0)
    return child


def genetic(dist, pop: int, gens: int, rng: random.Random, p_mut: float = 0.2) -> list:
    """A small genetic algorithm: tournament selection, order crossover, segment-reversal mutation, elitism."""
    n = len(dist)
    P = [rng.sample(range(n), n) for _ in range(pop)]
    for _ in range(gens):
        P.sort(key=lambda t: tour_length(t, dist))
        nxt = P[:2]
        while len(nxt) < pop:
            a = min(rng.sample(P, 3), key=lambda t: tour_length(t, dist))
            b = min(rng.sample(P, 3), key=lambda t: tour_length(t, dist))
            c = order_crossover(a, b, rng)
            if rng.random() < p_mut:
                i, j = sorted(rng.sample(range(n), 2))
                c[i:j + 1] = reversed(c[i:j + 1])
            nxt.append(c)
        P = nxt
    return min(P, key=lambda t: tour_length(t, dist))


def local_search_experiment(n: int = 20, runs: int = 100, seed: int = 0) -> dict:
    """Gap to the Held-Karp optimum (relative) and share of runs reaching it, for a random tour, 2-opt hill climbing
    from a random tour, simulated annealing (20000 steps) and the genetic algorithm (40 x 100 tours)."""
    _, dist = cities(n, seed)
    opt = held_karp(dist)
    rng = random.Random(seed)
    res = {"random": [], "two_opt": [], "anneal": [], "genetic": []}
    for _ in range(runs):
        t = list(range(n))
        rng.shuffle(t)
        res["random"].append(tour_length(t, dist))
        res["two_opt"].append(tour_length(two_opt(t[:], dist), dist))
        res["anneal"].append(tour_length(anneal(dist, 20000, 0.5, 0.001, rng), dist))
        res["genetic"].append(tour_length(genetic(dist, 40, 100, rng), dist))
    out = {"optimum": opt}
    for k, v in res.items():
        out[k] = {"gap": sum(x / opt - 1 for x in v) / runs, "optimal": sum(abs(x - opt) < 1e-9 for x in v) / runs}
    return out


# ---------------------------------------------- 5. constraint satisfaction: n-queens and scheduling
def queens_consistent(var, val, assign) -> bool:
    return all(val != v and abs(val - v) != abs(var - k) for k, v in assign.items())


class Counter:
    def __init__(self, f):
        self.f, self.calls = f, 0

    def __call__(self, *a):
        self.calls += 1
        return self.f(*a)


def queens_nodes(n: int, forward: bool, mrv: bool = True) -> dict:
    """Assignments tried to find the first solution of n-queens."""
    domains = {i: list(range(n)) for i in range(n)}
    nodes = [0]

    def consistent(var, val, assign):
        return queens_consistent(var, val, assign)

    def bt(assign):
        if len(assign) == n:
            return dict(assign)
        free = [v for v in domains if v not in assign]
        var = min(free, key=lambda v: len(domains[v])) if mrv else free[0]
        for val in list(domains[var]):
            if consistent(var, val, assign):
                nodes[0] += 1
                assign[var] = val
                pruned = prune(var, val, assign, domains, consistent) if forward else {}
                if pruned is not None:
                    r = bt(assign)
                    if r:
                        return r
                    restore(domains, pruned)
                del assign[var]
        return None
    sol = bt({})
    return {"nodes": nodes[0], "solution": sol}


def count_queens(n: int) -> int:
    """Number of solutions of n-queens (exhaustive backtracking with bitmasks)."""
    full = (1 << n) - 1

    def go(cols, d1, d2):
        if cols == full:
            return 1
        total, free = 0, full & ~(cols | d1 | d2)
        while free:
            bit = free & -free
            free ^= bit
            total += go(cols | bit, ((d1 | bit) << 1) & full, (d2 | bit) >> 1)
        return total
    return go(0, 0, 0)


def ac3(domains: dict, constraints: dict) -> tuple[dict, list]:
    """AC-3 on binary constraints {(x, y): predicate(vx, vy)}: shrink domains until every value has a support.
    Returns the reduced domains and the removals in order."""
    dom = {k: list(v) for k, v in domains.items()}
    arcs = deque(constraints.keys())
    log = []
    while arcs:
        x, y = arcs.popleft()
        ok = constraints[(x, y)]
        removed = [vx for vx in dom[x] if not any(ok(vx, vy) for vy in dom[y])]
        if removed:
            dom[x] = [v for v in dom[x] if v not in removed]
            log.append((x, y, removed))
            arcs.extend((z, w) for (z, w) in constraints if w == x and z != y)
    return dom, log


def scheduling_example() -> dict:
    """Worked example: three jobs in slots 1-3 on one machine. A before B, B before C (precedence), all different."""
    lt = lambda a, b: a < b
    gt = lambda a, b: a > b
    cons = {("A", "B"): lt, ("B", "A"): gt, ("B", "C"): lt, ("C", "B"): gt}
    return ac3({"A": [1, 2, 3], "B": [1, 2, 3], "C": [1, 2, 3]}, cons)


def shift_schedule(staff: int = 6, days: int = 7, need: int = 2, min_days: int = 2, max_days: int = 3,
                   unavailable=None) -> dict:
    """Assign `need` staff to each day. Every person works between min_days and max_days, never three days in a row,
    and never on a day they are unavailable. Variables: days; values: pairs of staff. Backtracking with MRV and
    forward checking (the listing's backtrack)."""
    unavailable = unavailable or {(0, 0), (0, 1), (1, 5), (1, 6), (2, 2), (3, 3), (4, 4), (5, 0)}
    values = list(itertools.combinations(range(staff), need))
    domains = {d: [v for v in values if not any((p, d) in unavailable for p in v)] for d in range(days)}

    def consistent(day, pair, assign):
        trial = dict(assign)
        trial[day] = pair
        left = days - len(trial)
        for p in range(staff):
            k = sum(p in v for v in trial.values())
            if k > max_days or k + left < min_days:
                return False
            for d in range(days - 2):
                if all(d + i in trial and p in trial[d + i] for i in range(3)):
                    return False
        return True
    sizes = [len(domains[d]) for d in range(days)]
    calls = Counter(consistent)
    sol = backtrack({}, domains, calls, forward=True)
    return {"solution": sol, "checks": calls.calls, "domain_sizes": sizes}


# ---------------------------------------------- 6. adversarial search
class TicTacToe:
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

    def winner(self, s):
        for a, b, c in self.LINES:
            if s[a] and s[a] == s[b] == s[c]:
                return s[a]
        return 0

    def terminal(self, s):
        return self.winner(s) != 0 or all(s)

    def to_move(self, s):
        return 1 if s.count(1) == s.count(2) else 2

    def utility(self, s):
        """+1 if the player to move has won (never happens), -1 if the opponent has won, 0 for a draw."""
        w = self.winner(s)
        return 0 if w == 0 else (1 if w == self.to_move(s) else -1)

    def children(self, s):
        p = self.to_move(s)
        return [s[:i] + (p,) + s[i + 1:] for i in range(9) if s[i] == 0]


class CountingGame:
    """Wraps a game and counts the nodes visited (one per call of terminal)."""

    def __init__(self, game):
        self.g, self.nodes = game, 0

    def terminal(self, s):
        self.nodes += 1
        return self.g.terminal(s)

    def utility(self, s):
        return self.g.utility(s)

    def children(self, s):
        return self.g.children(s)


def minimax(state, game) -> float:
    if game.terminal(state):
        return game.utility(state)
    return max(-minimax(c, game) for c in game.children(state))


def tictactoe_experiment() -> dict:
    """Value of the empty board and nodes visited by plain minimax and by alpha-beta (natural move order and with
    the center and corners tried first)."""
    empty = (0,) * 9
    g = CountingGame(TicTacToe())
    v = minimax(empty, g)
    plain = g.nodes
    g = CountingGame(TicTacToe())
    va = alphabeta(empty, g)
    natural = g.nodes

    class Ordered(TicTacToe):
        ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)

        def children(self, s):
            p = self.to_move(s)
            return [s[:i] + (p,) + s[i + 1:] for i in self.ORDER if s[i] == 0]
    g = CountingGame(Ordered())
    vo = alphabeta(empty, g)
    return {"value": v, "value_ab": va, "value_ordered": vo, "minimax_nodes": plain, "alphabeta_nodes": natural,
            "ordered_nodes": g.nodes}


def worked_tree() -> dict:
    """Worked example: depth-2 tree, MAX at the root, three MIN nodes with leaves (5, 9, 7), (3, 8, 1), (6, 2, 11).
    Minimax value and which leaves alpha-beta evaluates (left to right)."""
    leaves = [[5, 9, 7], [3, 8, 1], [6, 2, 11]]
    seen, alpha = [], -math.inf
    best = -math.inf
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


# ---------------------------------------------- Nim and MCTS
def nim_moves(state):
    return [tuple(sorted(state[:i] + (state[i] - k,) + state[i + 1:])) for i in range(len(state))
            for k in range(1, state[i] + 1)]


def nim_winning(state) -> bool:
    """Bouton: the player to move wins exactly when the XOR of the heaps is not 0."""
    x = 0
    for h in state:
        x ^= h
    return x != 0


def mcts_move(state, iters: int, rng: random.Random, c: float = math.sqrt(2), per_edge: bool = True):
    """UCT on Nim (normal play: whoever takes the last object wins), random playouts. Returns the most visited
    move. Statistics are kept per edge (parent, child): the same position can be reached along different paths
    (a transposition), and pooling its counts by state lets visits made through another parent decide this
    parent's move. per_edge=False reproduces that mistake. Wins are counted for the player who made the move."""
    Ns, N, W, kids = {}, {}, {}, {}
    key = (lambda p, t: (p, t)) if per_edge else (lambda p, t: t)

    def playout(s):
        """Random game from s; 1 if the player to move in s wins."""
        turn = 0
        while any(s):
            s = rng.choice(nim_moves(s))
            turn ^= 1
        return turn                               # odd number of moves: the mover of s took the last object

    for _ in range(iters):
        path, s = [state], state
        while s in kids and any(s):
            p = s
            s = max(kids[p], key=lambda t: ucb1(W.get(key(p, t), 0), N.get(key(p, t), 0), Ns[p], c))
            path.append(s)
        if any(s) and s not in kids:
            kids[s] = nim_moves(s)
            t = rng.choice(kids[s])
            path.append(t)
            s = t
        # res = 1 if the player who moved INTO s wins; an empty s means that player took the last object
        res = 1 - playout(s) if any(s) else 1
        for i in range(len(path) - 1, 0, -1):
            e = key(path[i - 1], path[i])
            N[e] = N.get(e, 0) + 1
            W[e] = W.get(e, 0) + res
            res = 1 - res
        for node in path:
            Ns[node] = Ns.get(node, 0) + 1
    return max(kids[state], key=lambda t: N.get(key(state, t), 0))


def nim_positions(max_heaps=(1, 3, 5, 7)) -> list:
    """All winning positions (XOR != 0) with heaps bounded by max_heaps, as sorted tuples."""
    seen = set()
    for hs in itertools.product(*(range(m + 1) for m in max_heaps)):
        s = tuple(sorted(hs))
        if any(s) and nim_winning(s):
            seen.add(s)
    return sorted(seen)


def mcts_experiment(iters_list=(10, 30, 100, 300, 1000, 3000), seeds=(0, 1, 2, 3, 4), per_edge: bool = True) -> list:
    """Share of winning Nim positions (heaps up to 1, 3, 5, 7) where MCTS picks a winning move (one to XOR 0),
    averaged over seeds and rounded to 3 decimals (the figure's coordinates)."""
    pos = nim_positions()
    out = []
    for it in iters_list:
        ok = 0
        for seed in seeds:
            rng = random.Random(seed)
            ok += sum(not nim_winning(mcts_move(s, it, rng, per_edge=per_edge)) for s in pos)
        out.append((it, round(ok / (len(pos) * len(seeds)), 3)))
    return out


def random_move_rate() -> float:
    """Share of winning positions where a uniformly random move is winning, averaged over positions."""
    pos = nim_positions()
    return sum(sum(not nim_winning(t) for t in nim_moves(s)) / len(nim_moves(s)) for s in pos) / len(pos)


def search_effort(n: int = 20, runs: int = 100, seed: int = 0) -> dict:
    """Work done by the two methods of local_search_experiment: mean number of segment reversals that 2-opt tries from a
    random tour (the loop of two_opt, counted), and the number of offspring tours the genetic algorithm builds."""
    _, dist = cities(n, seed)
    rng = random.Random(seed)
    tried = []
    for _ in range(runs):
        tour = list(range(n))
        rng.shuffle(tour)
        count, improved = 0, True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 2, n if i else n - 1):
                    count += 1
                    a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
                    if dist[a][c] + dist[b][d] < dist[a][b] + dist[c][d] - 1e-12:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
        tried.append(count)
    return {"two_opt_tried": sum(tried) / runs, "genetic_offspring": (40 - 2) * 100}
