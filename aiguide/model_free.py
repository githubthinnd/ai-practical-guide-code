"""Model-free reinforcement learning (chapter: Model-Free Reinforcement Learning).

The environments are the MDPs of aiguide.mdp (the 3x3 gridworld and the inventory problem), whose exact values are
known from linear solves. Every learning algorithm here sees only sampled transitions, and its estimates are compared
with those exact answers: Monte Carlo and TD(0) against the value of the random policy, Q-learning against Q*, SARSA
against the optimal epsilon-greedy action values, and linear TD against its exact fixed point and the best linear fit.
Requires numpy.
"""
import numpy as np

from aiguide import mdp


# ---------------------------------------------- listings
def mc_update(V, counts, episode, gamma):
    """Every-visit Monte Carlo: walk the episode backwards,
    accumulate the return G and move V(s) to the running
    mean of the returns seen from s."""
    G = 0.0
    for s, r in reversed(episode):
        G = r + gamma * G
        counts[s] += 1
        V[s] += (G - V[s]) / counts[s]


def td0_update(V, s, r, s_next, done, alpha, gamma):
    """TD(0): move V(s) towards the one-step target
    r + gamma V(s'), which bootstraps on the current V."""
    target = r + (0.0 if done else gamma * V[s_next])
    V[s] += alpha * (target - V[s])


def q_learning_update(Q, s, a, r, s_next, done, alpha, gamma):
    """Off-policy target: the best action in s', whatever
    action the agent will actually take there."""
    target = r + (0.0 if done else gamma * Q[s_next].max())
    Q[s, a] += alpha * (target - Q[s, a])


def sarsa_update(Q, s, a, r, s_next, a_next, done, alpha, gamma):
    """On-policy target: the action a' the agent did take."""
    target = r + (0.0 if done else gamma * Q[s_next, a_next])
    Q[s, a] += alpha * (target - Q[s, a])


def linear_td_update(w, phi, s, r, s_next, alpha, gamma):
    """Semi-gradient TD(0) for V(s) = phi[s] . w: the target
    is treated as a constant, so the gradient is phi[s]."""
    delta = r + gamma * phi[s_next] @ w - phi[s] @ w
    w += alpha * delta * phi[s]


# ---------------------------------------------- the gridworld as a simulator
GAMMA = 0.9
START = 6                                       # bottom-left square (2, 0)
TERMINAL = {2, 5}                               # goal (0, 2) and trap (1, 2)


class Grid:
    """Sampled transitions of the gridworld of aiguide.mdp: a move succeeds with probability 0.8, otherwise the agent
    stays; every move costs 1, entering the goal pays +10 and entering the trap -10."""

    def __init__(self, rng):
        self.rng = rng
        self.P, self.R = mdp.gridworld()

    def step(self, s, a):
        nxt = s
        r, c = divmod(s, 3)
        dr, dc = list(mdp.MOVES.values())[a]
        t = 3 * min(max(r + dr, 0), 2) + min(max(c + dc, 0), 2)
        if self.rng.random() < 1 - mdp.SLIP:
            nxt = t
        reward = -1.0 + (10.0 if nxt == 2 and s != 2 else 0.0) - (10.0 if nxt == 5 and s != 5 else 0.0)
        return nxt, reward, nxt in TERMINAL


def random_policy_value(gamma: float = GAMMA) -> np.ndarray:
    """Exact value of the uniformly random policy: solve (I - gamma P_pi) V = r_pi."""
    P, R = mdp.gridworld()
    P_pi = sum(P) / 4
    r_pi = sum(R) / 4
    live = [s for s in range(9) if s not in TERMINAL]
    V = np.zeros(9)
    A = np.eye(len(live)) - gamma * P_pi[np.ix_(live, live)]
    V[live] = np.linalg.solve(A, r_pi[live])
    return V


LIVE = [s for s in range(9) if s not in TERMINAL]


def random_episode(env, start):
    s, ep = start, []
    while s not in TERMINAL:
        a = int(env.rng.integers(4))
        s2, r, done = env.step(s, a)
        ep.append((s, r, s2, done))
        s = s2
    return ep


def prediction_experiment(checkpoints=(10, 30, 100, 300, 1000), runs: int = 100, alphas=(0.02, 0.1, "1/n"),
                          seed: int = 0) -> dict:
    """Evaluate the random policy from episodes that start in a uniformly random non-terminal square: RMSE over the 7
    live squares of every-visit Monte Carlo and of TD(0) with constant step sizes or step 1/n(s), against the exact value, after each
    checkpoint number of episodes (mean over runs). The same episodes feed every method."""
    exact = random_policy_value()
    rng = np.random.default_rng(seed)
    env = Grid(rng)
    out = {"mc": np.zeros(len(checkpoints)), **{f"td{a}": np.zeros(len(checkpoints)) for a in alphas}}
    for _ in range(runs):
        V_mc, cnt = np.zeros(9), np.zeros(9)
        V_td = {a: np.zeros(9) for a in alphas}
        n_td = np.zeros(9)
        k = 0
        for n in range(1, checkpoints[-1] + 1):
            ep = random_episode(env, LIVE[int(rng.integers(len(LIVE)))])
            mc_update(V_mc, cnt, [(s, r) for s, r, _, _ in ep], GAMMA)
            for s, r, s2, d in ep:
                n_td[s] += 1
                for a in alphas:
                    td0_update(V_td[a], s, r, s2, d, 1 / n_td[s] if a == "1/n" else a, GAMMA)
            if n == checkpoints[k]:
                rm = lambda V: float(np.sqrt(np.mean((V[LIVE] - exact[LIVE]) ** 2)))
                out["mc"][k] += rm(V_mc) / runs
                for a in alphas:
                    out[f"td{a}"][k] += rm(V_td[a]) / runs
                k += 1
    mean_len = np.mean([len(random_episode(env, START)) for _ in range(2000)])
    return {"exact": exact.tolist(), "checkpoints": list(checkpoints), **{k: v.tolist() for k, v in out.items()},
            "mean_length_from_start": float(mean_len)}


# ---------------------------------------------- control: Q-learning and SARSA
def exact_q(eps: float = 0.0, gamma: float = GAMMA, iters: int = 5000) -> np.ndarray:
    """Q of the optimal policy among epsilon-greedy policies (eps = 0 gives Q*): iterate
    Q(s, a) = R(s, a) + gamma sum_s' P(s'|s, a) V(s'), V(s) = (1 - eps) max_a Q(s, a) + eps mean_a Q(s, a)."""
    P, R = mdp.gridworld()
    Q = np.zeros((9, 4))
    for _ in range(iters):
        V = (1 - eps) * Q.max(1) + eps * Q.mean(1)
        V[list(TERMINAL)] = 0.0
        Q = np.stack([R[a] + gamma * P[a] @ V for a in range(4)], 1)
        Q[list(TERMINAL)] = 0.0
    return Q


def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return int(rng.choice(best))


def control_experiment(episodes: int = 20_000, eps: float = 0.1, seeds: int = 10, seed: int = 0) -> dict:
    """Q-learning and SARSA from the start square with epsilon-greedy behaviour and step size 1/n(s, a)^0.6.
    Returns, averaged over seeds: the learned Q at the decision squares (1, 0), (1, 1), (2, 0); the maximum error
    over live state-action pairs against Q* and against the optimal epsilon-greedy Q; the mean return per episode and
    the share of episodes ending in the trap over the last half of learning. Errors compare max_a Q(s, a) with the
    exact max over the live squares (rarely tried actions are not estimated well by either algorithm)."""
    q_star, q_eps = exact_q(0.0), exact_q(eps)
    out = {}
    for algo in ("q_learning", "sarsa"):
        tables, trap, ret = [], 0, 0.0
        for k in range(seeds):
            rng = np.random.default_rng(seed + k)
            env = Grid(rng)
            Q, n = np.zeros((9, 4)), np.zeros((9, 4))
            for e in range(episodes):
                s = START
                a = eps_greedy(Q, s, eps, rng)
                G, disc = 0.0, 1.0
                while True:
                    s2, r, done = env.step(s, a)
                    n[s, a] += 1
                    alpha = 1 / n[s, a] ** 0.6
                    a2 = eps_greedy(Q, s2, eps, rng) if not done else 0
                    if algo == "q_learning":
                        q_learning_update(Q, s, a, r, s2, done, alpha, GAMMA)
                    else:
                        sarsa_update(Q, s, a, r, s2, a2, done, alpha, GAMMA)
                    G += disc * r
                    disc *= GAMMA
                    if done:
                        if e >= episodes // 2:
                            trap += s2 == 5
                            ret += G
                        break
                    s, a = s2, a2
            tables.append(Q)
        Q = np.mean(tables, 0)
        half = seeds * (episodes - episodes // 2)
        V = Q.max(1)
        out[algo] = {"Q": Q.tolist(), "V": V.tolist(), "err_star": float(np.abs(V - q_star.max(1))[LIVE].max()),
                     "err_eps": float(np.abs(V - q_eps.max(1))[LIVE].max()), "trap_share": trap / half,
                     "mean_return": ret / half}
    out["q_star"] = q_star.tolist()
    out["q_eps"] = q_eps.tolist()
    return out


def hand_episodes(alpha: float = 0.5, gamma: float = GAMMA) -> list:
    """The worked example: two Q-learning episodes along (0, 0) -E-> (0, 1) -E-> goal, starting from Q = 0."""
    Q = np.zeros((9, 4))
    E = list(mdp.MOVES).index("E")
    out = []
    for _ in range(2):
        q_learning_update(Q, 0, E, -1.0, 1, False, alpha, gamma)
        q_learning_update(Q, 1, E, 9.0, 2, True, alpha, gamma)
        out.append((float(Q[0, E]), float(Q[1, E])))
    return out


# ---------------------------------------------- value function approximation on the inventory problem
def inventory_chain(gamma: float = 0.9):
    """The inventory MDP under the optimal (2, 12) policy of the 0.9-discounted problem: transition matrix, rewards,
    exact value and stationary distribution."""
    P, R = mdp.inventory()
    pol = mdp.order_up_to(2, 12)
    P_pi = np.array([P[pol[s]][s] for s in range(mdp.CAP + 1)])
    r_pi = np.array([R[pol[s]][s] for s in range(mdp.CAP + 1)])
    V = np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)
    w, v = np.linalg.eig(P_pi.T)
    d = np.real(v[:, np.argmin(np.abs(w - 1))])
    d = np.abs(d) / np.abs(d).sum()
    return P_pi, r_pi, V, d


def features(cap: int = mdp.CAP, degree: int = 2) -> np.ndarray:
    x = np.arange(cap + 1) / cap
    return np.stack([x ** k for k in range(degree + 1)], 1)


def approximation_experiment(gamma: float = 0.9, degree: int = 2, steps: int = 400_000, seed: int = 0) -> dict:
    """Linear value function V(s) = phi(s) . w with polynomial features: the best fit in the stationary-weighted norm
    (projection), the TD fixed point Phi^T D (Phi - gamma P Phi) w = Phi^T D r, and semi-gradient TD(0) run on one long
    simulated trajectory with step size 0.5 / (1 + t / 1000). Errors are root mean squares weighted by the stationary
    distribution; also the Tsitsiklis--Van Roy factor 1 / sqrt(1 - gamma^2)."""
    P_pi, r_pi, V, d = inventory_chain(gamma)
    phi = features(degree=degree)
    D = np.diag(d)
    w_proj = np.linalg.solve(phi.T @ D @ phi, phi.T @ D @ V)
    w_td = np.linalg.solve(phi.T @ D @ (phi - gamma * P_pi @ phi), phi.T @ D @ r_pi)
    rng = np.random.default_rng(seed)
    cum = P_pi.cumsum(1)
    w = np.zeros(phi.shape[1])
    s = 0
    for t in range(steps):
        s2 = int(np.searchsorted(cum[s], rng.random(), side="right"))
        r = r_pi[s] + 0.0                                    # expected reward of the state (the policy is fixed)
        linear_td_update(w, phi, s, r, s2, 0.5 / (1 + t / 1000), gamma)
        s = s2
    err = lambda u: float(np.sqrt(d @ (phi @ u - V) ** 2))
    return {"V0": float(V[0]), "V12": float(V[12]), "err_proj": err(w_proj), "err_td": err(w_td), "err_sim": err(w),
            "gap_sim_td": float(np.sqrt(d @ (phi @ (w - w_td)) ** 2)), "factor": 1 / np.sqrt(1 - gamma ** 2),
            "w_proj": w_proj.tolist(), "w_td": w_td.tolist(), "w_sim": w.tolist(), "V_scale": float(np.sqrt(d @ V ** 2))}


def divergence(gamma: float = 0.9, alpha: float = 0.1, steps: int = 100, w0: float = 1.0) -> dict:
    """Two states with features 1 and 2 (V = w and 2w), every reward 0, so the true values are 0 and representable.
    Off-policy updates on the transition from state 1 to state 2 only: w <- w + alpha (2 gamma w - w), growing by the
    factor 1 + alpha (2 gamma - 1) per update."""
    phi = np.array([[1.0], [2.0]])
    w = np.array([w0])
    for _ in range(steps):
        linear_td_update(w, phi, 0, 0.0, 1, alpha, gamma)
    return {"w": float(w[0]), "formula": w0 * (1 + alpha * (2 * gamma - 1)) ** steps, "factor": 1 + alpha * (2 * gamma - 1)}


def prediction_points() -> dict:
    """Figure coordinates: RMSE (three decimals) against the number of episodes."""
    r = prediction_experiment()
    return {k: [(float(n), round(v, 3)) for n, v in zip(r["checkpoints"], r[k])] for k in ("mc", "td0.02", "td0.1", "td1/n")}
