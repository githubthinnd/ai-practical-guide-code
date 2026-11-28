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
