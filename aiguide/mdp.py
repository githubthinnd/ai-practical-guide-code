"""Markov decision processes and dynamic programming (chapter: Markov Decision Processes and Dynamic Programming).

Every experiment has a known answer. The MDPs (a two-state choice between a quick and a slow reward, a 3x3 gridworld and
an inventory problem with Poisson demand) are fully specified, so values and optimal policies are computed exactly by
solving linear systems and are checked by value iteration, policy iteration and simulation. The bandits have known arm
means, so regret is measured against the best arm and against the Lai--Robbins lower bound. All rewards, prices and
probabilities are illustrative assumptions stated in the chapter. Requires numpy.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def evaluate(P, R, policy, gamma):
    """Exact value of a deterministic policy: solve
    (I - gamma P_pi) V = R_pi. P[a] is S x S, R[a] has S."""
    S = len(policy)
    P_pi = np.array([P[policy[s]][s] for s in range(S)])
    R_pi = np.array([R[policy[s]][s] for s in range(S)])
    return np.linalg.solve(np.eye(S) - gamma * P_pi, R_pi)


def value_iteration(P, R, gamma, tol=1e-8):
    """Repeat the Bellman optimality backup until the largest
    change is below tol (1 - gamma) / (2 gamma); the greedy
    policy is then tol-optimal."""
    V = np.zeros(P[0].shape[0])
    sweeps = 0
    while True:
        Q = np.array([R[a] + gamma * P[a] @ V
                      for a in range(len(P))])
        V_new, sweeps = Q.max(0), sweeps + 1
        if np.abs(V_new - V).max() < tol * (1 - gamma) / (2 * gamma):
            return V_new, Q.argmax(0), sweeps
        V = V_new


def policy_iteration(P, R, gamma):
    """Alternate exact evaluation and greedy improvement
    until the policy no longer changes."""
    S = P[0].shape[0]
    policy, idx = np.zeros(S, int), np.arange(S)
    for it in range(1, 1000):
        V = evaluate(P, R, policy, gamma)
        Q = np.array([R[a] + gamma * P[a] @ V
                      for a in range(len(P))])
        keep = Q[policy, idx] >= Q.max(0) - 1e-12
        new = np.where(keep, policy, Q.argmax(0))
        if (new == policy).all():
            return V, policy, it
        policy = new


def ucb1(counts, sums, t):
    """UCB1 arm choice: mean plus sqrt(2 ln t / n)."""
    if (counts == 0).any():
        return int(np.argmin(counts))
    bonus = np.sqrt(2 * np.log(t) / counts)
    return int(np.argmax(sums / counts + bonus))


def thompson(counts, sums, rng):
    """Thompson sampling for Bernoulli arms, Beta(1, 1) prior:
    play the arm with the largest draw from its posterior."""
    draws = rng.beta(1 + sums, 1 + counts - sums)
    return int(np.argmax(draws))


# ---------------------------------------------- 1. a quick reward or a slow one
def two_state(gamma: float) -> dict:
    """State 0: 'quick' pays 1 and stays; 'slow' pays 0 and moves to state 1, which pays 4 and returns to state 0.
    Exact values of the two stationary policies and the policy found by value iteration."""
    P = [np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])]   # actions quick, slow (state 1: same)
    R = [np.array([1.0, 4.0]), np.array([0.0, 4.0])]
    quick = evaluate(P, R, np.array([0, 0]), gamma)
    slow = evaluate(P, R, np.array([1, 0]), gamma)
    V, pol, _ = value_iteration(P, R, gamma)
    return {"quick": quick.tolist(), "slow": slow.tolist(), "vi": V.tolist(), "policy": int(pol[0]),
            "quick_formula": 1 / (1 - gamma), "slow_formula": 4 * gamma / (1 - gamma ** 2)}


def discounted_return(rewards, gamma):
    return sum(r * gamma ** t for t, r in enumerate(rewards))


# ---------------------------------------------- 3. the 3x3 gridworld
GOAL, TRAP, STEP, SLIP = (0, 2), (1, 2), -1.0, 0.2
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def gridworld(slip: float = SLIP, step: float = STEP, goal: float = 10.0, trap: float = -10.0):
    """3x3 grid, states numbered row by row; the goal (0, 2) and the trap (1, 2) are absorbing with value 0. A move
    succeeds with probability 1 - slip, otherwise the agent stays put; every move costs `step`, entering the goal pays
    `goal` and entering the trap `trap` (on top of the step cost). Returns P, R (expected reward of each state-action)."""
    S = 9
    P = [np.zeros((S, S)) for _ in MOVES]
    R = [np.zeros(S) for _ in MOVES]
    for s in range(S):
        r, c = divmod(s, 3)
        for a, (dr, dc) in enumerate(MOVES.values()):
            if (r, c) in (GOAL, TRAP):
                P[a][s, s] = 1.0
                continue
            nr, nc = min(max(r + dr, 0), 2), min(max(c + dc, 0), 2)
            t = 3 * nr + nc
            P[a][s, t] += 1 - slip
            P[a][s, s] += slip
            bonus = goal if (nr, nc) == GOAL else trap if (nr, nc) == TRAP else 0.0
            R[a][s] = step + (1 - slip) * bonus
    return P, R


def gridworld_solution(gamma: float = 0.9) -> dict:
    """Optimal values and policy by value iteration and policy iteration, and the value of the 'go east, then north'
    policy that walks past the trap."""
    P, R = gridworld()
    V, pol, sweeps = value_iteration(P, R, gamma)
    Vp, polp, its = policy_iteration(P, R, gamma)
    names = list(MOVES)
    live = [s for s in range(9) if divmod(s, 3) not in (GOAL, TRAP)]
    risky = pol.copy()
    risky[8] = names.index("N")                             # from the bottom-right corner, straight north into the trap
    return {"V": V.tolist(), "policy": [names[a] for a in pol], "V_pi": Vp.tolist(),
            "max_gap": float(np.abs(V - Vp).max()),
            "ties": [s for s in live if np.sum(np.isclose(np.array([R[a][s] + gamma * P[a][s] @ V for a in range(4)]),
                                                          V[s], atol=1e-9)) > 1],
            "vi_sweeps": sweeps, "pi_iterations": its,
            "risky": evaluate(P, R, risky, gamma).tolist()}


# ---------------------------------------------- 4. inventory control
CAP, LAM, PRICE, UNIT, FIXED, HOLD = 20, 5.0, 10.0, 4.0, 15.0, 1.0


def poisson_pmf(lam, n):
    out = [math.exp(-lam)]
    for k in range(1, n):
        out.append(out[-1] * lam / k)
    return np.array(out)


def inventory(cap: int = CAP, lam: float = LAM, price: float = PRICE, unit: float = UNIT, fixed: float = FIXED,
              hold: float = HOLD):
    """Stock s in 0..cap; action q orders q units that arrive at once (q <= cap - s); Poisson(lam) demand, unmet demand
    is lost. Reward: price x sales - fixed cost if q > 0 - unit cost x q - hold x stock left. Returns P, R (infeasible
    actions get reward -inf)."""
    S = cap + 1
    big = 200
    pmf = poisson_pmf(lam, big)
    P = [np.zeros((S, S)) for _ in range(S)]
    R = [np.full(S, -np.inf) for _ in range(S)]
    for q in range(S):
        for s in range(S - q):
            y = s + q
            sales = np.minimum(np.arange(big), y)
            left = y - sales
            for k in range(big):
                P[q][s, left[k]] += pmf[k]
            R[q][s] = price * (pmf @ sales) - (fixed if q else 0.0) - unit * q - hold * (pmf @ left)
    return P, R


def order_up_to(s_low: int, s_high: int, cap: int = CAP) -> np.ndarray:
    """(s, S) policy: when stock <= s_low, order up to s_high."""
    return np.array([s_high - s if s <= s_low else 0 for s in range(cap + 1)])


def inventory_experiment(gammas=(0.9, 0.99)) -> dict:
    """For each discount: value iteration (sweeps), policy iteration (iterations), whether they agree, the optimal
    policy in (s, S) form, and the exact value from an empty shelf of the optimal policy and of two heuristics:
    order up to the mean demand every period, and order up to the optimal S whenever stock is below it."""
    P, R = inventory()
    out = {}
    for g in gammas:
        V, pol, sweeps = value_iteration(P, R, g)
        Vp, polp, its = policy_iteration(P, R, g)
        orders = pol.tolist()
        s_low = max(s for s in range(CAP + 1) if orders[s] > 0)
        s_high = s_low + orders[s_low]
        is_sS = bool((pol == order_up_to(s_low, s_high)).all())
        mean_up = order_up_to(int(LAM) - 1, int(LAM))
        every = order_up_to(s_high - 1, s_high)
        out[g] = {"vi_sweeps": sweeps, "pi_iterations": its, "agree": bool((pol == polp).all()),
                  "max_gap": float(np.abs(V - Vp).max()), "policy": orders, "s": s_low, "S": s_high, "is_sS": is_sS,
                  "V0": float(Vp[0]), "mean_up": float(evaluate(P, R, mean_up, g)[0]),
                  "every": float(evaluate(P, R, every, g)[0])}
    return out


def policy_convergence(gamma: float = 0.99, tol: float = 1e-8) -> dict:
    """Value iteration on the inventory MDP: the first sweep after which the greedy policy is already optimal, the
    sweeps needed to meet the stopping rule, and the predicted sweeps log(eps)/log(gamma) for the same error."""
    P, R = inventory()
    _, opt, total = value_iteration(P, R, gamma, tol)
    V = np.zeros(CAP + 1)
    first = None
    for k in range(1, total + 1):
        Q = np.array([R[a] + gamma * P[a] @ V for a in range(len(P))])
        V = Q.max(0)
        if first is None and (Q.argmax(0) == opt).all():
            first = k
    delta1 = float(np.abs(np.array([R[a] for a in range(len(R))]).max(0)).max())   # |V_1 - V_0| with V_0 = 0
    target = tol * (1 - gamma) / (2 * gamma)
    return {"first_optimal_policy": first, "sweeps": total, "delta1": delta1,
            "bound": math.ceil(math.log(target / delta1) / math.log(gamma)) + 1}


def simulate_inventory(policy, gamma: float = 0.99, n: int = 4000, horizon: int = 1500, seed: int = 0) -> float:
    """Mean discounted reward from an empty shelf over n simulated runs of `horizon` periods."""
    rng = np.random.default_rng(seed)
    s = np.zeros(n, int)
    total = np.zeros(n)
    for t in range(horizon):
        q = policy[s]
        y = s + q
        d = rng.poisson(LAM, n)
        sales = np.minimum(d, y)
        left = y - sales
        r = PRICE * sales - FIXED * (q > 0) - UNIT * q - HOLD * left
        total += gamma ** t * r
        s = left
    return float(total.mean())


# ---------------------------------------------- 5. bandits
ARMS = np.array([0.10, 0.12, 0.14, 0.16, 0.20])           # conversion rates of five offer variants


def bernoulli_kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def lai_robbins(T: int, arms=ARMS) -> float:
    """Asymptotic lower bound on expected regret: sum over suboptimal arms of gap / KL(mu_i, mu*) times ln T."""
    best = arms.max()
    return sum((best - m) / bernoulli_kl(m, best) for m in arms if m < best) * math.log(T)


CHECKPOINTS = (500, 1000, 2000, 5000, 10000, 20000, 50000)


def run_bandits(T: int = 50_000, runs: int = 200, seed: int = 0, arms=ARMS, eps: float = 0.1) -> dict:
    """Cumulative regret (expected, from the arm means) after T plays, averaged over runs, for: uniform allocation
    (an A/B/n test for the whole horizon), epsilon-greedy, UCB1 and Thompson sampling; vectorised over runs. Also the
    regret at T/10 and the mean pulls of the best and second-best arms."""
    rng = np.random.default_rng(seed)
    K = len(arms)
    best = arms.max()
    gaps = best - arms
    out = {}
    for name in ("uniform", "eps_greedy", "ucb1", "thompson"):
        counts = np.zeros((runs, K))
        sums = np.zeros((runs, K))
        regret = np.zeros(runs)
        at_tenth = None
        curve = []
        rows = np.arange(runs)
        for t in range(1, T + 1):
            if name == "uniform":
                a = np.full(runs, (t - 1) % K)
            elif name == "eps_greedy":
                mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.inf)
                explore = rng.random(runs) < eps
                a = np.where(explore, rng.integers(0, K, runs), mean.argmax(1))
            elif name == "ucb1":
                if t <= K:
                    a = np.full(runs, t - 1)
                else:
                    a = (sums / counts + np.sqrt(2 * math.log(t) / counts)).argmax(1)
            else:
                a = rng.beta(1 + sums, 1 + counts - sums).argmax(1)
            reward = rng.random(runs) < arms[a]
            counts[rows, a] += 1
            sums[rows, a] += reward
            regret += gaps[a]
            if t == T // 10:
                at_tenth = float(regret.mean())
            if t in CHECKPOINTS:
                curve.append((t, float(regret.mean())))
        order = np.argsort(arms)
        out[name] = {"regret": float(regret.mean()), "regret_sd": float(regret.std(ddof=1)), "tenth": at_tenth, "curve": curve,
                     "pulls_best": float(counts[:, order[-1]].mean()), "pulls_second": float(counts[:, order[-2]].mean())}
    out["lower_bound"] = lai_robbins(T, arms)
    out["lower_bound_tenth"] = lai_robbins(T // 10, arms)
    out["uniform_formula"] = T * gaps.mean()
    out["eps_formula"] = eps * T * gaps.mean()
    return out


def ab_precision(T: int = 50_000, arms=ARMS) -> dict:
    """Standard error of the estimated difference between the two best arms, given the mean pulls of each policy."""
    r = run_bandits(T)
    b, s = arms[-1], arms[-2]
    se = lambda nb, ns: math.sqrt(b * (1 - b) / nb + s * (1 - s) / ns)
    return {k: se(r[k]["pulls_best"], r[k]["pulls_second"]) for k in ("uniform", "thompson")}


def regret_points() -> dict:
    """Figure coordinates: mean regret at the checkpoints, one decimal."""
    r = run_bandits()
    return {k: [(float(t), round(v, 1)) for t, v in r[k]["curve"]] for k in ("uniform", "eps_greedy", "ucb1", "thompson")}
