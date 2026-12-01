"""Worked answers to the [C] exercises of the Reinforcement Learning part (Appendix E).

Each function reproduces the numbers printed in book/appendices/solutions/reinforcement-learning/{vi,en}.tex and calls
the chapters' own functions (aiguide/mdp.py, aiguide/model_free.py, aiguide/deep_rl.py). Requires numpy.
"""
import math

import numpy as np

from aiguide import deep_rl, mdp, model_free

# ---------------------------------------------------------------- MDP and dynamic programming
def returns() -> dict:
    """Exercise mdp-dp:c1: G_0 of two reward sequences at two discounts, and the discount where they tie
    (the real root of 2 + 10 g^3 = 3 + 3 g)."""
    out = {g: (mdp.discounted_return([2, 0, 0, 10], g), mdp.discounted_return([3, 3, 0, 0], g)) for g in (0.9, 0.5)}
    roots = np.roots([10, 0, -3, -1])
    out["tie"] = float(next(r.real for r in roots if abs(r.imag) < 1e-12 and 0 < r.real < 1))
    return out


TABLE_V = {(0, 0): 6.2760, (0, 1): 8.5366, (1, 0): 4.2911, (1, 1): 6.2760, (2, 1): 4.2911}   # tab:mdp-dp:grid


def bellman_at_11() -> dict:
    """Exercise mdp-dp:c2: Q*((1, 1), a) for the four moves, from the rounded values of the chapter's table and from
    the exact values of value iteration."""
    slip_part = -1 + 0.9 * TABLE_V[(1, 1)]                    # slip: stay in (1, 1), pay the step
    succeed = {"N": -1 + 0.9 * TABLE_V[(0, 1)], "S": -1 + 0.9 * TABLE_V[(2, 1)],
               "E": -1 - 10.0, "W": -1 + 0.9 * TABLE_V[(1, 0)]}
    table = {a: 0.8 * v + 0.2 * slip_part for a, v in succeed.items()}
    P, R = mdp.gridworld()
    V = np.array(mdp.gridworld_solution()["V"])
    exact = {a: float(R[i][4] + 0.9 * P[i][4] @ V) for i, a in enumerate(mdp.MOVES)}
    return {"slip": slip_part, "succeed": succeed, "table": table, "exact": exact}


def ucb_example() -> dict:
    """Exercise mdp-dp:c3 with the chapter's ucb1: (N, k) = (40, 8), (10, 3), (2, 0) at t = 52."""
    N, k = np.array([40.0, 10.0, 2.0]), np.array([8.0, 3.0, 0.0])
    bonus = np.sqrt(2 * math.log(52) / N)
    return {"ln": math.log(52), "mean": (k / N).tolist(), "bonus": bonus.tolist(), "index": (k / N + bonus).tolist(),
            "choice": mdp.ucb1(N, k, 52), "beta": [(1 + int(ki), 1 + int(Ni - ki)) for Ni, ki in zip(N, k)]}


# ---------------------------------------------------------------- model-free RL
def mc_episode() -> dict:
    """Exercise model-free-rl:c1: (1, 1) -N-> (0, 1), slip in (0, 1), then -E-> goal; every-visit MC from V = 0."""
    s11, s01 = 4, 1
    episode = [(s11, -1.0), (s01, -1.0), (s01, 9.0)]
    G, Gs = 0.0, []
    for _, r in reversed(episode):
        G = r + 0.9 * G
        Gs.append(G)
    V, counts = np.zeros(9), np.zeros(9)
    model_free.mc_update(V, counts, episode, 0.9)
    return {"G": Gs[::-1], "V11": float(V[s11]), "V01": float(V[s01]), "N01": int(counts[s01])}


def sarsa_two_episodes(alpha: float = 0.5, gamma: float = 0.9) -> dict:
    """Exercise model-free-rl:c2 with the chapter's sarsa_update. Episode 1: (0, 0) -E-> (0, 1) -E-> goal. Episode 2:
    (0, 0) -E-> (0, 1) -S-> (1, 1) -N-> (0, 1) -E-> goal (the detour south, then back north and east)."""
    N, S, E = (list(mdp.MOVES).index(a) for a in "NSE")
    Q = np.zeros((9, 4))
    model_free.sarsa_update(Q, 0, E, -1.0, 1, E, False, alpha, gamma)
    model_free.sarsa_update(Q, 1, E, 9.0, 2, 0, True, alpha, gamma)
    after1 = (float(Q[0, E]), float(Q[1, E]))
    model_free.sarsa_update(Q, 0, E, -1.0, 1, S, False, alpha, gamma)
    q00 = float(Q[0, E])
    model_free.sarsa_update(Q, 1, S, -1.0, 4, N, False, alpha, gamma)
    model_free.sarsa_update(Q, 4, N, -1.0, 1, E, False, alpha, gamma)
    model_free.sarsa_update(Q, 1, E, 9.0, 2, 0, True, alpha, gamma)
    return {"after1": after1, "q00": q00, "q01S": float(Q[1, S]), "q11N": float(Q[4, N]), "q01E": float(Q[1, E]),
            "qlearning": model_free.hand_episodes(alpha, gamma)[1][0]}


def td_fixed_point_constant_feature(seed: int = 0, n: int = 6, gamma: float = 0.9) -> dict:
    """Exercise model-free-rl:c3, checked on a random chain: with phi(s) = 1 the TD fixed point, r_bar / (1 - gamma)
    and the d-weighted projection of V^pi coincide."""
    rng = np.random.default_rng(seed)
    P = rng.random((n, n))
    P /= P.sum(1, keepdims=True)
    r = rng.normal(size=n)
    w, v = np.linalg.eig(P.T)
    d = np.real(v[:, np.argmin(np.abs(w - 1))])
    d /= d.sum()
    Phi, D = np.ones((n, 1)), np.diag(d)
    w_td = np.linalg.solve(Phi.T @ D @ (Phi - gamma * P @ Phi), Phi.T @ D @ r)[0]
    V = np.linalg.solve(np.eye(n) - gamma * P, r)
    return {"w_td": float(w_td), "formula": float(d @ r / (1 - gamma)), "w_proj": float(d @ V)}


# ---------------------------------------------------------------- deep RL
def dqn_targets(gamma: float = 0.9) -> dict:
    """Exercise deep-rl:c1: targets r + gamma (1 - d) max Q', squared errors and their mean, and the Huber mean used
    by the chapter's dqn_loss (smooth L1 with threshold 1)."""
    y = np.array([-1 + gamma * (1 - 0) * 6, 9 + gamma * (1 - 1) * 0])
    q = np.array([4.0, 7.0])
    err = y - q
    huber = np.where(np.abs(err) < 1, 0.5 * err ** 2, np.abs(err) - 0.5)
    return {"y": y.tolist(), "sq": (err ** 2).tolist(), "mse": float(np.mean(err ** 2)), "huber": float(huber.mean())}


def ppo_cases() -> dict:
    """Exercise deep-rl:c2 with the chapter's ppo_clip_objective."""
    ratio, adv = np.array([1.1, 1.3, 0.7, 0.9]), np.array([3.0, 3.0, -1.0, -1.0])
    return {"unclipped": (ratio * adv).tolist(), "clipped": (np.clip(ratio, 0.8, 1.2) * adv).tolist(),
            "L": deep_rl.ppo_clip_objective(ratio, adv).tolist()}


def kl_beta2() -> dict:
    """Exercise deep-rl:c3 with the chapter's kl_example at beta = 1, 2 and 10."""
    out = deep_rl.kl_example(betas=(1.0, 2.0, 10.0))
    pi_ref, reward = np.array([0.5, 0.3, 0.2]), np.array([1.0, 2.0, 0.0])
    weights = pi_ref * np.exp(reward / 2.0)
    out["weights"] = weights.tolist()
    out["total"] = float(weights.sum())
    return out


# ============================================== [N] exercises (Appendix E, advanced)
def random_mdp(seed: int, S: int = 6, A: int = 3):
    """A random finite MDP: P[a] row-stochastic S x S, R[a] standard normal rewards."""
    rng = np.random.default_rng(seed)
    P = [rng.dirichlet(np.ones(S), size=S) for _ in range(A)]
    R = [rng.normal(size=S) for _ in range(A)]
    return P, R


def q_table(P, R, V, gamma):
    """Q(s, a) = R(s, a) + gamma sum_s' P(s' | s, a) V(s'), as an A x S array."""
    return np.array([R[a] + gamma * P[a] @ V for a in range(len(P))])


# ---------------------------------------------- mdp-dp:n1  stopping rule of value iteration
def stopping_rule(eps: float = 1.0, gamma: float = 0.99, problem: str = "inventory", P=None, R=None) -> dict:
    """Run value iteration until ||V_{k+1} - V_k|| < eps (1 - gamma) / (2 gamma). Report the sweeps, the actual error
    ||V_{k+1} - V*|| (bound eps / 2) and the suboptimality of the policies greedy with respect to V_{k+1} and to V_k
    (bound eps). V* is the exact value of the policy found by policy iteration."""
    if P is None:
        P, R = mdp.inventory() if problem == "inventory" else mdp.gridworld()
    V_star = mdp.policy_iteration(P, R, gamma)[0]
    V, k = np.zeros(P[0].shape[0]), 0
    while True:
        Q_old = q_table(P, R, V, gamma)
        V_new, k = Q_old.max(0), k + 1
        if np.abs(V_new - V).max() < eps * (1 - gamma) / (2 * gamma):
            break
        V = V_new
    gap = lambda pol: float(np.abs(mdp.evaluate(P, R, pol, gamma) - V_star).max())
    return {"sweeps": k, "err_value": float(np.abs(V_new - V_star).max()),
            "err_greedy_new": gap(q_table(P, R, V_new, gamma).argmax(0)),
            "err_greedy_old": gap(Q_old.argmax(0)), "eps": eps}


# ---------------------------------------------- mdp-dp:n2  policy iteration is monotone
def policy_iteration_trace(gamma: float = 0.99, P=None, R=None) -> dict:
    """The chapter's policy iteration (ties keep the old action), recording V^{pi_k} at every iteration; also the number
    of feasible deterministic policies (the product of the feasible action counts) and the optimal value."""
    if P is None:
        P, R = mdp.inventory()
    S = P[0].shape[0]
    policy, idx, values, policies = np.zeros(S, int), np.arange(S), [], []
    for it in range(1, 1000):
        V = mdp.evaluate(P, R, policy, gamma)
        values.append(V)
        policies.append(policy.copy())
        Q = q_table(P, R, V, gamma)
        keep = Q[policy, idx] >= Q.max(0) - 1e-12
        new = np.where(keep, policy, Q.argmax(0))
        if (new == policy).all():
            break
        policy = new
    counts = [sum(bool(np.isfinite(R[a][s])) for a in range(len(P))) for s in range(S)]
    V_vi = mdp.value_iteration(P, R, gamma, tol=1e-9)[0]
    return {"iterations": it, "values": values, "policies": policies,
            "feasible": math.prod(counts), "V_vi": V_vi}


def improvement_theorem(seed: int, gamma: float = 0.9, S: int = 6, A: int = 3) -> float:
    """Random MDP, random policy pi, then a random pi' among the actions with Q^pi(s, a) >= V^pi(s) at every state:
    the smallest entry of V^{pi'} - V^pi (the theorem says it is >= 0)."""
    P, R = random_mdp(seed, S, A)
    rng = np.random.default_rng(seed + 1000)
    pi = rng.integers(A, size=S)
    V = mdp.evaluate(P, R, pi, gamma)
    Q = q_table(P, R, V, gamma)
    pi2 = np.array([rng.choice(np.flatnonzero(Q[:, s] >= V[s] - 1e-12)) for s in range(S)])
    return float((mdp.evaluate(P, R, pi2, gamma) - V).min())


# ---------------------------------------------- model-free-rl:n1  the TD fixed point
def td_bound_check(gamma: float = 0.9, seed: int = 0, chain=None, Phi=None) -> dict:
    """||P V||_D <= ||V||_D on random V, the TD fixed point equals the fixed point of Pi T, Pythagoras for the error
    and the 1 / sqrt(1 - gamma^2) bound. Default: the chapter's inventory chain and quadratic features."""
    if chain is None:
        P_pi, r_pi, V, d = model_free.inventory_chain(gamma)
        Phi = model_free.features()
    else:
        P_pi, r_pi, d = chain
        V = np.linalg.solve(np.eye(len(d)) - gamma * P_pi, r_pi)
    D = np.diag(d)
    norm = lambda x: float(np.sqrt(d @ x ** 2))
    rng = np.random.default_rng(seed)
    ratio = max(norm(P_pi @ x) / norm(x) for x in rng.normal(size=(200, len(d))))
    Pi = Phi @ np.linalg.solve(Phi.T @ D @ Phi, Phi.T @ D)
    A = Phi.T @ D @ (Phi - gamma * P_pi @ Phi)
    w_td = np.linalg.solve(A, Phi.T @ D @ r_pi)
    v_td = Phi @ w_td
    fixed = float(np.abs(Pi @ (r_pi + gamma * P_pi @ v_td) - v_td).max())
    e_td, e_proj, e_mid = norm(V - v_td), norm(V - Pi @ V), norm(Pi @ V - v_td)
    G = np.linalg.cholesky(Phi.T @ D @ Phi)                 # ||Phi x||_D = ||G^T x||
    Gi = np.linalg.inv(G)
    pd = float(np.linalg.eigvalsh(Gi @ (A + A.T) @ Gi.T / 2).min())
    return {"ratio": ratio, "fixed": fixed, "err_td": e_td, "err_proj": e_proj, "mid": e_mid,
            "bound": e_proj / math.sqrt(1 - gamma ** 2), "factor": 1 / math.sqrt(1 - gamma ** 2),
            "stationary": float(np.abs(d @ P_pi - d).max()), "zero_weight": int((d < 1e-12).sum()),
            "min_curvature": pd}


def random_chain(seed: int, n: int = 8, k: int = 3) -> tuple:
    """A random ergodic chain (P, r, stationary d) and random features Phi (n x k)."""
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(n), size=n)
    r = rng.normal(size=n)
    w, v = np.linalg.eig(P.T)
    d = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    return (P, r, d / d.sum()), rng.normal(size=(n, k))


# ---------------------------------------------- model-free-rl:n2  on-policy updates in the two-state example
def two_state_on_policy(p: float, gamma: float) -> dict:
    """States 1 (feature 1) and 2 (feature 2); 1 -> 2, then 2 -> 2 w.p. p or terminate w.p. 1 - p; all rewards 0.
    Expected increment of w per update (divided by w) under the on-policy visit distribution d = (1 - p, 1) / (2 - p),
    the closed form, the threshold (5 - p) / (2 (1 + p)) on gamma, and the matrix Phi^T D (Phi - gamma P Phi)."""
    d1, d2 = (1 - p) / (2 - p), 1 / (2 - p)
    a1 = 2 * gamma - 1                          # state 1: delta = 2 gamma w - w, phi = 1
    a2 = p * 4 * (gamma - 1) + (1 - p) * (-4)   # state 2: phi = 2
    abar = d1 * a1 + d2 * a2
    Phi, D = np.array([[1.0], [2.0]]), np.diag([d1, d2])
    P = np.array([[0.0, 1.0], [0.0, p]])        # substochastic: 1 - p leaks to the end
    A = float((Phi.T @ D @ (Phi - gamma * P @ Phi))[0, 0])
    return {"d": (d1, d2), "abar": abar, "A": A,
            "closed": (2 * gamma * (1 + p) - (5 - p)) / (2 - p),
            "threshold": (5 - p) / (2 * (1 + p)),
            "visits": (np.array([d1, d2]) @ P - [d1, d2]).tolist()}


def two_state_simulation(p: float = 0.5, gamma: float = 0.9, alpha: float = 0.1, episodes: int = 200,
                         seed: int = 0) -> float:
    """Semi-gradient TD(0) along simulated episodes of the chain, from w = 1, with the chapter's update."""
    rng = np.random.default_rng(seed)
    phi = np.array([[1.0], [2.0], [0.0]])       # index 2 is the terminal state, value 0
    w = np.array([1.0])
    for _ in range(episodes):
        model_free.linear_td_update(w, phi, 0, 0.0, 1, alpha, gamma)
        while True:
            if rng.random() < p:
                model_free.linear_td_update(w, phi, 1, 0.0, 1, alpha, gamma)
            else:
                model_free.linear_td_update(w, phi, 1, 0.0, 2, alpha, gamma)
                break
    return float(w[0])


# ---------------------------------------------- deep-rl:n1  the KL-constrained objective
def kl_objective(pi, pi_ref, reward, beta) -> float:
    """E_pi[r] - beta KL(pi || pi_ref), with 0 log 0 = 0."""
    pi, pi_ref, reward = map(np.asarray, (pi, pi_ref, reward))
    m = pi > 0
    return float(pi @ reward - beta * np.sum(pi[m] * np.log(pi[m] / pi_ref[m])))


def kl_optimal_value(pi_ref=(0.5, 0.3, 0.2), reward=(1.0, 2.0, 0.0), beta: float = 1.0, seed: int = 0) -> dict:
    """beta log Z against the objective at the closed-form optimum, its reward and KL parts, the Gibbs identity
    J(pi) = beta log Z - beta KL(pi || pi*) on random pi, and the best objective among random pi."""
    pi_ref, reward = np.array(pi_ref, float), np.array(reward, float)
    Z = float(pi_ref @ np.exp(reward / beta))
    star = deep_rl.kl_regularized_optimum(pi_ref, reward, beta)
    rng = np.random.default_rng(seed)
    gap, best = 0.0, -math.inf
    for _ in range(500):
        pi = rng.dirichlet(np.ones(len(pi_ref)))
        J = kl_objective(pi, pi_ref, reward, beta)
        gibbs = beta * math.log(Z) - beta * float(np.sum(pi * np.log(pi / star)))
        gap, best = max(gap, abs(J - gibbs)), max(best, J)
    return {"Z": Z, "value": beta * math.log(Z), "J_star": kl_objective(star, pi_ref, reward, beta),
            "reward": float(star @ reward), "kl": float(np.sum(star * np.log(star / pi_ref))),
            "identity_gap": gap, "best_random": best}


def kl_random_case(seed: int, n: int = 5) -> dict:
    """kl_optimal_value on a random pi_ref, reward and beta."""
    rng = np.random.default_rng(seed)
    return kl_optimal_value(rng.dirichlet(np.ones(n)), rng.normal(size=n) * 2, float(rng.uniform(0.2, 3)), seed)


# ---------------------------------------------- deep-rl:n2  potential-based shaping
def shaped_gridworld(gamma: float = 0.9):
    """The gridworld with F = gamma Phi(s') - Phi(s) added in expectation, Phi = -2 x Manhattan distance to the goal
    and Phi = 0 at the two terminal states (goal 2, trap 5)."""
    P, R = mdp.gridworld()
    phi = np.array([-2.0 * (abs(s // 3 - 0) + abs(s % 3 - 2)) for s in range(9)])
    phi[[2, 5]] = 0.0
    R2 = [R[a] + gamma * P[a] @ phi - phi for a in range(4)]
    for a in range(4):
        R2[a][[2, 5]] = 0.0
    return P, R, R2, phi


def shaping_q_shift(gamma: float = 0.9, seed: int = 0) -> dict:
    """Largest |Q'(s, a) - (Q(s, a) - Phi(s))| over random stochastic policies at the non-terminal states (Q' uses the
    shaped reward), and whether the optimal policies of the two problems coincide."""
    P, R, R2, phi = shaped_gridworld(gamma)
    live = [s for s in range(9) if s not in (2, 5)]

    def q(Rw, pi):
        P_pi = sum(pi[:, [a]] * P[a] for a in range(4))
        r_pi = sum(pi[:, a] * Rw[a] for a in range(4))
        V = np.linalg.solve(np.eye(9) - gamma * P_pi, r_pi)
        return q_table(P, Rw, V, gamma)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(20):
        pi = rng.dirichlet(np.ones(4), size=9)
        diff = q(R2, pi) - (q(R, pi) - phi)
        worst = max(worst, float(np.abs(diff[:, live]).max()))
    V1, pol1, _ = mdp.policy_iteration(P, R, gamma)
    V2, pol2, _ = mdp.policy_iteration(P, R2, gamma)
    return {"worst": worst, "same_policy": bool((pol1[live] == pol2[live]).all()),
            "value_shift": float(np.abs((V1 - phi - V2)[live]).max())}


def bonus_not_potential(gamma: float = 0.9) -> dict:
    """The +2 bonus of the experiment, b(s') = 2 when s' is (0, 1) or (1, 1): the potentials forced by the self-loops,
    Phi(s) = b(s) / (gamma - 1), and the mismatch on the move (0, 0) -> (0, 1). Also the least-squares residual of
    b(s') = gamma Phi(s') - Phi(s) over every possible transition between non-terminal states (0 iff a Phi works)."""
    P, _ = mdp.gridworld()
    bonus = np.zeros(9)
    bonus[[1, 4]] = 2.0
    forced = bonus / (gamma - 1)
    pairs = sorted({(s, t) for a in range(4) for s in range(9) for t in range(9)
                    if P[a][s, t] > 0 and s not in (2, 5) and t not in (2, 5)})
    M = np.zeros((len(pairs), 9))
    for i, (s, t) in enumerate(pairs):
        M[i, t] += gamma
        M[i, s] -= 1
    b = np.array([bonus[t] for _, t in pairs])
    res = b - M @ np.linalg.lstsq(M, b, rcond=None)[0]
    return {"phi01": float(forced[1]), "phi00": float(forced[0]),
            "required": float(gamma * forced[1] - forced[0]), "residual": float(np.linalg.norm(res))}


# ================================================================ [A] exercises (Appendix E)
# Experiments that run longer than a second are memoised in the tests (memo_module); every seed is an argument.

# ---------------------------------------------- MDP and dynamic programming [A]
def demand_revenue_rewards():
    """The bug of exercise mdp-dp:a1: revenue computed on demand instead of sales, i.e. the correct reward plus
    price x (expected demand - expected sales)."""
    P, R = mdp.inventory()
    big = 200
    pmf = mdp.poisson_pmf(mdp.LAM, big)
    Rb = [r.copy() for r in R]
    for q in range(mdp.CAP + 1):
        for s in range(mdp.CAP + 1 - q):
            sales = np.minimum(np.arange(big), s + q)
            Rb[q][s] = R[q][s] + mdp.PRICE * (pmf @ np.arange(big) - pmf @ sales)
    return P, R, Rb


def simulate_inventory_stats(policy, gamma: float = 0.99, n: int = 4000, horizon: int = 1500, seed: int = 0) -> tuple:
    """As mdp.simulate_inventory (same random draws), but returns the mean and the standard error of the mean."""
    rng = np.random.default_rng(seed)
    s = np.zeros(n, int)
    total = np.zeros(n)
    for t in range(horizon):
        q = policy[s]
        y = s + q
        d = rng.poisson(mdp.LAM, n)
        sales = np.minimum(d, y)
        left = y - sales
        total += gamma ** t * (mdp.PRICE * sales - mdp.FIXED * (q > 0) - mdp.UNIT * q - mdp.HOLD * left)
        s = left
    return float(total.mean()), float(total.std(ddof=1) / math.sqrt(n))


def mdp_dp_a1(gamma: float = 0.99) -> dict:
    """Values under the buggy reward: the (3, 14) policy evaluated with it, the optimum it selects and that policy's
    true value; the simulation check that catches the bug (z-score of the exact value against the simulated mean)."""
    P, R, Rb = demand_revenue_rewards()
    opt = mdp.order_up_to(3, 14)
    Vb, pol_b, _ = mdp.policy_iteration(P, Rb, gamma)
    sim, se = simulate_inventory_stats(opt, gamma)
    exact_bug = float(mdp.evaluate(P, Rb, opt, gamma)[0])
    exact = float(mdp.evaluate(P, R, opt, gamma)[0])
    return {"exact": exact, "bug_opt": exact_bug, "bug_best": float(Vb[0]), "bug_policy": pol_b.tolist(),
            "bug_policy_true": float(mdp.evaluate(P, R, pol_b, gamma)[0]), "sim": sim, "se": se,
            "z_bug": (exact_bug - sim) / se, "z_ok": (exact - sim) / se,
            "never_order": mdp.PRICE * mdp.LAM / (1 - gamma)}


def lead_time_inventory(cap: int = mdp.CAP, lam: float = mdp.LAM):
    """Inventory with a one-week lead time. State (s, o): stock on hand s and the order o placed last week, which
    arrives now; s + o <= cap. Action q: units ordered now, arriving next week, with s + o + q <= cap. This week sells
    min(D, s + o); the costs of q are paid when it is ordered. Next state (left, q). Returns P, R, the state list."""
    states = [(s, o) for s in range(cap + 1) for o in range(cap + 1 - s)]
    index = {st: i for i, st in enumerate(states)}
    S = len(states)
    big = 200
    pmf = mdp.poisson_pmf(lam, big)
    P = [np.zeros((S, S)) for _ in range(cap + 1)]
    R = [np.full(S, -np.inf) for _ in range(cap + 1)]
    for q in range(cap + 1):
        for i, (s, o) in enumerate(states):
            y = s + o
            if y + q > cap:
                P[q][i, i] = 1.0                            # infeasible: never chosen (reward -inf)
                continue
            sales = np.minimum(np.arange(big), y)
            left = y - sales
            for k in range(big):
                P[q][i, index[(left[k], q)]] += pmf[k]
            R[q][i] = mdp.PRICE * (pmf @ sales) - (mdp.FIXED if q else 0.0) - mdp.UNIT * q - mdp.HOLD * (pmf @ left)
    return P, R, states


def mdp_dp_a2(gamma: float = 0.99) -> dict:
    """Policy iteration on the lead-time model. The optimal order as a function of the inventory position s + o, whether
    it is an (s, S) rule in the position, and the value from an empty shelf with nothing on order, against 1739.24."""
    P, R, states = lead_time_inventory()
    V, pol, its = mdp.policy_iteration(P, R, gamma)
    Vv, polv, _ = mdp.value_iteration(P, R, gamma)
    by_pos = {}
    for (s, o), q in zip(states, pol):
        by_pos.setdefault(s + o, set()).add(int(q))
    consistent = all(len(v) == 1 for v in by_pos.values())
    orders = {p: min(v) for p, v in by_pos.items()}
    s_low = max(p for p, q in orders.items() if q > 0)
    s_high = s_low + orders[s_low]
    is_sS = consistent and all(orders[p] == (s_high - p if p <= s_low else 0) for p in orders)
    i0 = states.index((0, 0))
    return {"states": len(states), "iterations": its, "agree": bool((pol == polv).all()), "consistent": consistent,
            "s": s_low, "S": s_high, "is_sS": is_sS, "orders": orders, "V0": float(V[i0]),
            "no_lead": float(mdp.inventory_experiment((gamma,))[gamma]["V0"])}


def drifting_bandits(T: int = 50_000, runs: int = 200, change: int = 25_000, new_best: float = 0.11,
                     decay: float = 0.999, eps: float = 0.1, seed: int = 0) -> dict:
    """The chapter's five arms; after `change` plays the best arm (0.20) drops to new_best, so the 0.16 arm becomes best.
    Regret against the best arm at each time, averaged over runs, for epsilon-greedy, UCB1, Thompson, and Thompson
    whose counts are multiplied by `decay` every play (discounted posterior). Also regret in each half, and the share
    of plays on the new best arm in the last 5000 plays."""
    rng = np.random.default_rng(seed)
    K = len(mdp.ARMS)
    out = {}
    for name in ("eps_greedy", "ucb1", "thompson", "thompson_decay"):
        counts = np.zeros((runs, K))
        sums = np.zeros((runs, K))
        regret = np.zeros(runs)
        first = None
        late = np.zeros(runs)
        rows = np.arange(runs)
        for t in range(1, T + 1):
            arms = mdp.ARMS.copy()
            if t > change:
                arms[4] = new_best
            gaps = arms.max() - arms
            if name == "eps_greedy":
                mean = np.where(counts > 0, sums / np.maximum(counts, 1e-300), np.inf)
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
            if name == "thompson_decay":
                counts *= decay
                sums *= decay
            counts[rows, a] += 1
            sums[rows, a] += reward
            regret += gaps[a]
            if t == change:
                first = regret.copy()
            if t > T - 5000:
                late += a == 3
        out[name] = {"regret": float(regret.mean()), "first": float(first.mean()),
                     "second": float((regret - first).mean()), "late_share": float(late.mean() / 5000)}
    out["eps_floor"] = eps * (T - change) * float(np.mean(0.16 - np.array([0.10, 0.12, 0.14, 0.16, new_best])))
    out["effective_memory"] = 1 / (1 - decay)
    return out


# ---------------------------------------------- Model-free RL [A]
def eps_greedy_value(Q, eps: float, gamma: float = model_free.GAMMA) -> np.ndarray:
    """Exact value of the epsilon-greedy policy with respect to a fixed table Q (ties split evenly) on the gridworld."""
    P, R = mdp.gridworld()
    pi = np.full((9, 4), eps / 4)
    for s in range(9):
        best = np.flatnonzero(np.isclose(Q[s], Q[s].max()))
        pi[s, best] += (1 - eps) / len(best)
    P_pi = sum(pi[:, a:a + 1] * P[a] for a in range(4))
    r_pi = sum(pi[:, a] * R[a] for a in range(4))
    live = model_free.LIVE
    V = np.zeros(9)
    V[live] = np.linalg.solve(np.eye(len(live)) - gamma * P_pi[np.ix_(live, live)], r_pi[live])
    return V


def model_free_a1(eps: float = 0.2) -> dict:
    """The chapter's control experiment with epsilon = 0.2, and exact values from the start square: the greedy optimal
    policy (what 'converged to the optimum' promises), the epsilon-greedy policy around Q* (what Q-learning actually
    runs while learning) and the best epsilon-greedy policy (SARSA's target)."""
    r = model_free.control_experiment(eps=eps)
    q_star, q_eps = model_free.exact_q(0.0), model_free.exact_q(eps)
    st = model_free.START
    return {"q_learning": {k: r["q_learning"][k] for k in ("err_star", "err_eps", "trap_share", "mean_return")},
            "sarsa": {k: r["sarsa"][k] for k in ("err_star", "err_eps", "trap_share", "mean_return")},
            "v_greedy": float(q_star.max(1)[st]), "v_eps_qstar": float(eps_greedy_value(q_star, eps)[st]),
            "v_eps_best": float(eps_greedy_value(q_eps, eps)[st])}


def model_free_a2(checkpoints=(10, 30, 100, 300, 1000), runs: int = 100, alphas=(0.02, 0.1, "1/n"), seed: int = 0) -> dict:
    """fig:model-free-rl:prediction with every episode starting at (2, 0): mean visits per episode of each live square,
    and the error |V - V_pi| per square after the last checkpoint (mean over runs), plus the RMSE curves."""
    exact = model_free.random_policy_value()
    rng = np.random.default_rng(seed)
    env = model_free.Grid(rng)
    live = model_free.LIVE
    keys = ["mc"] + [f"td{a}" for a in alphas]
    curve = {k: np.zeros(len(checkpoints)) for k in keys}
    final = {k: np.zeros(9) for k in keys}
    visits = np.zeros(9)
    for _ in range(runs):
        V_mc, cnt = np.zeros(9), np.zeros(9)
        V_td = {a: np.zeros(9) for a in alphas}
        n_td = np.zeros(9)
        k = 0
        for n in range(1, checkpoints[-1] + 1):
            ep = model_free.random_episode(env, model_free.START)
            model_free.mc_update(V_mc, cnt, [(s, r) for s, r, _, _ in ep], model_free.GAMMA)
            for s, r, s2, d in ep:
                n_td[s] += 1
                for a in alphas:
                    model_free.td0_update(V_td[a], s, r, s2, d, 1 / n_td[s] if a == "1/n" else a, model_free.GAMMA)
            if n == checkpoints[k]:
                ests = {"mc": V_mc, **{f"td{a}": V_td[a] for a in alphas}}
                for key, V in ests.items():
                    curve[key][k] += float(np.sqrt(np.mean((V[live] - exact[live]) ** 2))) / runs
                k += 1
        visits += n_td / checkpoints[-1] / runs
        for key, V in {"mc": V_mc, **{f"td{a}": V_td[a] for a in alphas}}.items():
            final[key] += np.abs(V - exact) / runs
    rare = min(live, key=lambda s: visits[s])
    return {"visits": visits.tolist(), "rare": rare, "exact": exact.tolist(),
            "curve": {k: v.tolist() for k, v in curve.items()}, "final": {k: v.tolist() for k, v in final.items()}}


def projection_and_td(phi, gamma: float = 0.9) -> dict:
    """Weighted RMS errors of the projection and of the TD fixed point for features phi on the (2, 12) inventory chain."""
    P_pi, r_pi, V, d = model_free.inventory_chain(gamma)
    D = np.diag(d)
    w_proj = np.linalg.lstsq(np.sqrt(D) @ phi, np.sqrt(D) @ V, rcond=None)[0]
    w_td = np.linalg.lstsq(phi.T @ D @ (phi - gamma * P_pi @ phi), phi.T @ D @ r_pi, rcond=None)[0]
    err = lambda u: float(np.sqrt(d @ (phi @ u - V) ** 2))
    return {"proj": err(w_proj), "td": err(w_td), "ratio": err(w_td) / err(w_proj), "params": phi.shape[1]}


def model_free_a3(gamma: float = 0.9) -> dict:
    """Polynomial features of degree 1, 2, 3 on s / 20, and indicators of the groups {0..4}, {5..9}, {10..14},
    {15..19}, {20} (21 states, so the last group has one state), against the bound 1 / sqrt(1 - gamma^2)."""
    out = {f"deg{k}": projection_and_td(model_free.features(degree=k), gamma) for k in (1, 2, 3)}
    groups = np.arange(mdp.CAP + 1) // 5
    out["groups"] = projection_and_td(np.eye(groups.max() + 1)[groups], gamma)
    out["bound"] = 1 / math.sqrt(1 - gamma ** 2)
    _, _, V, d = model_free.inventory_chain(gamma)
    out["V_scale"] = float(np.sqrt(d @ V ** 2))
    out["mass_20"] = float(d[20])
    return out


# ---------------------------------------------- Deep RL [A]
def dqn_trace(variant: str = "no_replay", steps: int = 20_000, seed: int = 0, n: int = 5, gamma: float = 0.9,
              buffer: int = 10_000, batch: int = 64, target_every: int = 500, eps: float = 0.2, lr: float = 1e-3,
              window: int = 2000) -> dict:
    """deep_rl.dqn_experiment, line for line (same random draws, same final network), that also records the mean
    training loss and the exact value of the greedy policy (mean over live squares) after every `window` steps."""
    import torch
    from torch import nn
    P, R, terminal = deep_rl.grid(n)
    live = [s for s in range(n * n) if s not in terminal]
    coords = torch.tensor([[s // n / (n - 1), s % n / (n - 1)] for s in range(n * n)], dtype=torch.float32)
    rng = np.random.default_rng(seed)
    losses, trace = [], []
    with deep_rl.one_thread():
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
        target = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
        target.load_state_dict(net.state_dict())
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        mem = np.zeros((buffer, 5))
        filled, pos = 0, 0
        s = live[int(rng.integers(len(live)))]
        for t in range(steps):
            if rng.random() < eps:
                a = int(rng.integers(4))
            else:
                with torch.no_grad():
                    a = int(net(coords[s][None]).argmax())
            s2, r, done = deep_rl.sample_step(P, R, s, a, rng, n, terminal)
            mem[pos] = (s, a, r, s2, done)
            pos, filled = (pos + 1) % buffer, min(filled + 1, buffer)
            if variant == "no_replay":
                idx = np.array([(pos - 1) % buffer])
            elif filled >= batch:
                idx = rng.integers(0, filled, batch)
            else:
                idx = None
            if idx is not None:
                b = mem[idx]
                tb = (coords[b[:, 0].astype(int)], torch.tensor(b[:, 1], dtype=torch.long),
                      torch.tensor(b[:, 2], dtype=torch.float32), coords[b[:, 3].astype(int)],
                      torch.tensor(b[:, 4], dtype=torch.float32))
                loss = deep_rl.dqn_loss(net, net if variant == "no_target" else target, tb, gamma)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
            if (t + 1) % target_every == 0:
                target.load_state_dict(net.state_dict())
            if (t + 1) % window == 0:
                with torch.no_grad():
                    Q = net(coords).numpy().astype(float)
                trace.append((t + 1, float(np.mean(losses[-window:])),
                              float(mdp.evaluate(P, R, Q.argmax(1), gamma)[live].mean())))
            s = live[int(rng.integers(len(live)))] if done else s2
    V_star, _, _ = mdp.value_iteration(P, R, gamma)
    return {"trace": trace, "optimal": float(V_star[live].mean())}


def deep_rl_a1(seeds=(0, 1, 2, 3, 4)) -> dict:
    """Loss and greedy-policy value over training for DQN and the no-replay variant (5 seeds each)."""
    out = {}
    for v in ("dqn", "no_replay"):
        runs = [dqn_trace(v, seed=k) for k in seeds]
        tr = np.array([[row[1:] for row in r["trace"]] for r in runs])          # seeds x windows x (loss, value)
        out[v] = {"loss": tr[:, :, 0].mean(0).tolist(), "value": tr[:, :, 1].mean(0).tolist(),
                  "final_values": tr[:, -1, 1].tolist(), "loss_by_seed": tr[:, :, 0].tolist(),
                  "value_by_seed": tr[:, :, 1].tolist()}
    out["steps"] = [row[0] for row in runs[0]["trace"]]
    out["optimal"] = runs[0]["optimal"]
    return out


def reinforce_learned_baseline(episodes: int = 4000, seed: int = 0, gamma: float = 0.9, theta_seed: int = 3,
                               alpha: float = 0.05) -> dict:
    """The REINFORCE experiment of the chapter (same policy, same episodes) with a baseline learned by TD(0) during the
    run. 'before': each episode's gradient uses the baseline learned from earlier episodes only (a function of the
    state given the past, so unbiased); 'after': the baseline is first updated on the same episode (it now depends on
    the episode's returns, so it can bias the estimate). Also the plain and exact-V baselines on the same episodes."""
    theta = np.random.default_rng(theta_seed).normal(0, 0.5, (9, 4))
    theta[[2, 5]] = 0.0
    J, g_exact, V = deep_rl.exact_policy_gradient(theta, gamma)
    pi = deep_rl.softmax_rows(theta)
    rng = np.random.default_rng(seed)
    env = model_free.Grid(rng)
    Vb = np.zeros(9)
    est = {"plain": [], "exact": [], "before": [], "after": []}
    for _ in range(episodes):
        s, ep, trans = 6, [], []
        while s not in (2, 5):
            a = int(rng.choice(4, p=pi[s]))
            s2, r, done = env.step(s, a)
            ep.append((s, a, r))
            trans.append((s, r, s2, done))
            s = s2
        est["plain"].append(deep_rl.reinforce_gradient(theta, ep, gamma))
        est["exact"].append(deep_rl.reinforce_gradient(theta, ep, gamma, V))
        est["before"].append(deep_rl.reinforce_gradient(theta, ep, gamma, Vb.copy()))
        for s_, r_, s2_, d_ in trans:
            model_free.td0_update(Vb, s_, r_, s2_, d_, alpha, gamma)
        est["after"].append(deep_rl.reinforce_gradient(theta, ep, gamma, Vb.copy()))
    norm = float(np.linalg.norm(g_exact))
    out = {"grad_norm": norm, "baseline_final_err": float(np.abs(Vb - V)[[0, 1, 3, 4, 6, 7, 8]].max())}
    for k, v in est.items():
        v = np.array(v)
        var = float(v.var(0, ddof=1).sum())
        out[k] = {"variance": var, "rel_err_mean": float(np.linalg.norm(v.mean(0) - g_exact) / norm),
                  "rel_err_predicted": math.sqrt(var / episodes) / norm}
        if k in ("before", "after"):
            late = v[episodes // 2:]
            out[k]["variance_late"] = float(late.var(0, ddof=1).sum())
    return out


def bandit_kl_stop(iterations: int = 60, batch: int = 32, epochs: int = 10, lr: float = 0.5, kl_max: float = 0.02,
                   runs: int = 300, seed: int = 0) -> dict:
    """deep_rl.bandit_policy_experiment's "pg_epochs" variant (10 unclipped steps on each batch, same random draws) with
    early stopping: after each step, stop the remaining steps of that batch when KL(old || new) exceeds kl_max."""
    rng = np.random.default_rng(seed)
    best = deep_rl.BANDIT.argmax()
    finals, wrong, kls, used = [], 0, [], []
    for _ in range(runs):
        th = np.zeros(3)
        for _ in range(iterations):
            p_old = np.exp(th - th.max())
            p_old /= p_old.sum()
            a = rng.choice(3, size=batch, p=p_old)
            r = (rng.random(batch) < deep_rl.BANDIT[a]).astype(float)
            adv = r - r.mean()
            k = 0
            for k in range(1, epochs + 1):
                p = np.exp(th - th.max())
                p /= p.sum()
                ratio = p[a] / p_old[a]
                g = np.zeros(3)
                for i in range(batch):
                    dlog = -p.copy()
                    dlog[a[i]] += 1.0
                    g += ratio[i] * adv[i] * dlog
                th = th + lr * g / batch
                p_new = np.exp(th - th.max())
                p_new /= p_new.sum()
                if np.sum(p_old * np.log(p_old / p_new)) > kl_max:
                    break
            used.append(k)
            p_new = np.exp(th - th.max())
            p_new /= p_new.sum()
            kls.append(float(np.sum(p_old * np.log(p_old / p_new))))
        p = np.exp(th - th.max())
        p /= p.sum()
        finals.append(float(p @ deep_rl.BANDIT))
        wrong += int(p.argmax() != best)
    return {"final": float(np.mean(finals)), "wrong": wrong / runs, "kl": float(np.mean(kls)),
            "kl_max": float(np.max(kls)), "steps": float(np.mean(used))}


def deep_rl_a3(lrs=(1.0, 2.0, 4.0), runs: int = 300) -> dict:
    """KL early stopping against PPO and the unclipped 10-step variant at the three step sizes of tab:deep-rl:ppo."""
    return {lr: {"kl_stop": bandit_kl_stop(lr=lr, runs=runs),
                 "ppo": deep_rl.bandit_policy_experiment("ppo", lr=lr, runs=runs),
                 "pg_epochs": deep_rl.bandit_policy_experiment("pg_epochs", lr=lr, runs=runs)} for lr in lrs}


def inventory_model_check(R, gamma: float = 0.99, n: int = 4000, horizon: int = 1500, seed: int = 0) -> dict:
    """The test of exercise mdp-dp:a1: exact values from an empty shelf under the reward table R, against an
    independent simulation that charges revenue on units sold, for the (3, 14) policy, the 'order up to the mean'
    policy and 'never order'. Returns the z-score of each policy (never order: the exact value itself, which must be 0)."""
    P, _ = mdp.inventory()
    out = {}
    for name, pol in (("optimal", mdp.order_up_to(3, 14)), ("mean_up", mdp.order_up_to(int(mdp.LAM) - 1, int(mdp.LAM)))):
        sim, se = simulate_inventory_stats(pol, gamma, n, horizon, seed)
        out[name] = (float(mdp.evaluate(P, R, pol, gamma)[0]) - sim) / se
    out["never"] = float(mdp.evaluate(P, R, np.zeros(mdp.CAP + 1, int), gamma)[0])
    return out
