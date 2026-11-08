"""Deep reinforcement learning (chapter: Deep Reinforcement Learning).

Every experiment has a known answer. A 5x5 gridworld has exact optimal values from value iteration, so a deep Q-network
and its ablations are scored against V*; the policy gradient of the 3x3 gridworld is computed exactly, so REINFORCE is
checked for bias and variance; a three-armed bandit has known means, so PPO and plain policy gradient are scored by the
exact expected reward; offline learning is scored by the exact value of the learned policy; and the KL-regularized
objective used in LLM training has a closed-form optimum. All rewards and probabilities are illustrative assumptions.
Requires numpy; the DQN experiment also needs torch (one CPU thread, deterministic).
"""
import math
from contextlib import contextmanager

import numpy as np

from aiguide import mdp


# ---------------------------------------------- listings
def dqn_loss(q_net, target_net, batch, gamma):
    """DQN loss on a replay minibatch: Huber loss between
    Q(s, a) and r + gamma max_b Q_target(s', b), with no
    bootstrap from terminal states."""
    import torch
    import torch.nn.functional as F
    s, a, r, s2, done = batch
    q = q_net(s).gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():
        best = target_net(s2).max(1).values
        y = r + gamma * (1 - done) * best
    return F.smooth_l1_loss(q, y)


def reinforce_gradient(theta, episode, gamma, baseline=None):
    """REINFORCE estimate of the gradient of the discounted
    return for a tabular softmax policy: sum over steps of
    gamma^t (G_t - b(s_t)) grad log pi(a_t | s_t)."""
    grad = np.zeros_like(theta)
    G, steps = 0.0, []
    for s, a, r in reversed(episode):
        G = r + gamma * G
        steps.append((s, a, G))
    for t, (s, a, G) in enumerate(reversed(steps)):
        p = np.exp(theta[s] - theta[s].max())
        p /= p.sum()
        b = 0.0 if baseline is None else baseline[s]
        g = -p
        g[a] += 1.0                      # grad of log softmax
        grad[s] += gamma ** t * (G - b) * g
    return grad


def ppo_clip_objective(ratio, advantage, eps=0.2):
    """PPO's clipped surrogate: the minimum of the unclipped
    term and the term with the ratio clipped to [1-eps, 1+eps]."""
    clipped = np.clip(ratio, 1 - eps, 1 + eps)
    return np.minimum(ratio * advantage, clipped * advantage)


def kl_regularized_optimum(pi_ref, reward, beta):
    """Maximizer of E_pi[r] - beta KL(pi || pi_ref) over a
    finite set of responses: pi(y) proportional to
    pi_ref(y) exp(r(y) / beta)."""
    w = pi_ref * np.exp((reward - reward.max()) / beta)
    return w / w.sum()


# ---------------------------------------------- environments
def grid(n: int = 5, goal=(0, 4), traps=((1, 3), (2, 1), (3, 3)), slip: float = 0.2, step: float = -1.0,
         goal_reward: float = 10.0, trap_reward: float = -10.0, extra=None):
    """n x n gridworld in the style of aiguide.mdp: a move succeeds with probability 1 - slip, otherwise the agent
    stays; goal and traps are absorbing. `extra[s]` adds a reward for every move that ends in square s (used for
    reward shaping). Returns P, R and the set of terminal states."""
    S = n * n
    terminal = {goal[0] * n + goal[1], *[r * n + c for r, c in traps]}
    P = [np.zeros((S, S)) for _ in mdp.MOVES]
    R = [np.zeros(S) for _ in mdp.MOVES]
    for s in range(S):
        r, c = divmod(s, n)
        for a, (dr, dc) in enumerate(mdp.MOVES.values()):
            if s in terminal:
                P[a][s, s] = 1.0
                continue
            t = min(max(r + dr, 0), n - 1) * n + min(max(c + dc, 0), n - 1)
            P[a][s, t] += 1 - slip
            P[a][s, s] += slip
            bonus = lambda x: (goal_reward if x == goal[0] * n + goal[1] else trap_reward if x in terminal else 0.0)
            ex = (lambda x: 0.0) if extra is None else (lambda x: extra.get(x, 0.0))
            R[a][s] = step + (1 - slip) * (bonus(t) + ex(t)) + slip * ex(s)
    return P, R, terminal


def sample_step(P, R, s, a, rng, n, terminal, goal_reward=10.0, trap_reward=-10.0, goal=(0, 4)):
    """Sample one transition consistent with grid(): next state from P, reward = step + bonus of the square entered."""
    s2 = int(np.searchsorted(P[a][s].cumsum(), rng.random(), side="right"))
    if s2 != s and s2 in terminal:
        r = -1.0 + (goal_reward if s2 == goal[0] * n + goal[1] else trap_reward)
    else:
        r = -1.0
    return s2, r, s2 in terminal


@contextmanager
def one_thread():
    import torch
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


# ---------------------------------------------- 1. DQN and its ablations
def dqn_experiment(variant: str = "dqn", steps: int = 20_000, seed: int = 0, n: int = 5, gamma: float = 0.9,
                   buffer: int = 10_000, batch: int = 64, target_every: int = 500, eps: float = 0.2,
                   lr: float = 1e-3) -> dict:
    """Train a Q-network on (row, col) / (n - 1) inputs with exploring starts and epsilon-greedy behaviour.
    variant: "dqn" (replay + target network), "no_target" (target = online network), "no_replay" (one update per step on
    the latest transition, target network kept). Returns the mean and max |max_a Q - V*| over live squares and the mean
    exact value of the greedy policy over live start squares, against the mean of V*."""
    import torch
    from torch import nn
    P, R, terminal = grid(n)
    V_star, _, _ = mdp.value_iteration(P, R, gamma)
    live = [s for s in range(n * n) if s not in terminal]
    coords = torch.tensor([[s // n / (n - 1), s % n / (n - 1)] for s in range(n * n)], dtype=torch.float32)
    rng = np.random.default_rng(seed)
    with one_thread():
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
            s2, r, done = sample_step(P, R, s, a, rng, n, terminal)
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
                loss = dqn_loss(net, net if variant == "no_target" else target, tb, gamma)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if (t + 1) % target_every == 0:
                target.load_state_dict(net.state_dict())
            s = live[int(rng.integers(len(live)))] if done else s2
        with torch.no_grad():
            Q = net(coords).numpy().astype(float)
    err = np.abs(Q.max(1) - V_star)[live]
    pol = Q.argmax(1)
    V_pi = mdp.evaluate(P, R, pol, gamma)
    return {"mean_err": float(err.mean()), "max_err": float(err.max()), "greedy_value": float(V_pi[live].mean()),
            "optimal_value": float(V_star[live].mean())}


def dqn_table(seeds=(0, 1, 2, 3, 4)) -> dict:
    out = {}
    for v in ("dqn", "no_target", "no_replay"):
        runs = [dqn_experiment(v, seed=k) for k in seeds]
        out[v] = {k: [r[k] for r in runs] for k in runs[0]}
    return out


# ---------------------------------------------- 2. REINFORCE: bias and variance against the exact gradient
def softmax_rows(theta):
    p = np.exp(theta - theta.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def exact_policy_gradient(theta, gamma: float = 0.9, start: int = 6):
    """Exact J(theta) = V^pi(start) and its gradient for a tabular softmax policy on the 3x3 gridworld, by the policy
    gradient theorem: grad = sum_s rho(s) sum_a pi(a|s) grad log pi(a|s) Q(s, a), rho the discounted visit counts."""
    P, R = mdp.gridworld()
    pi = softmax_rows(theta)
    P_pi = sum(pi[:, a:a + 1] * P[a] for a in range(4))
    r_pi = sum(pi[:, a] * R[a] for a in range(4))
    V = np.linalg.solve(np.eye(9) - gamma * P_pi, r_pi)
    Q = np.stack([R[a] + gamma * P[a] @ V for a in range(4)], 1)
    e = np.zeros(9)
    e[start] = 1.0
    rho = np.linalg.solve((np.eye(9) - gamma * P_pi).T, e)
    grad = rho[:, None] * pi * (Q - V[:, None])
    for s in (2, 5):
        grad[s] = 0.0
    return float(V[start]), grad, V


def reinforce_experiment(episodes: int = 4000, seed: int = 0, gamma: float = 0.9, theta_seed: int = 3) -> dict:
    """REINFORCE estimates at a fixed random policy, without and with the exact state-value baseline: mean estimate
    against the exact gradient (relative error of the mean), and the total variance (sum over parameters) per episode."""
    theta = np.random.default_rng(theta_seed).normal(0, 0.5, (9, 4))
    theta[[2, 5]] = 0.0
    J, g_exact, V = exact_policy_gradient(theta, gamma)
    pi = softmax_rows(theta)
    rng = np.random.default_rng(seed)
    env_P, env_R = mdp.gridworld()
    from aiguide.model_free import Grid
    env = Grid(rng)
    est = {"plain": [], "baseline": []}
    for _ in range(episodes):
        s, ep = 6, []
        while s not in (2, 5):
            a = int(rng.choice(4, p=pi[s]))
            s2, r, _ = env.step(s, a)
            ep.append((s, a, r))
            s = s2
        est["plain"].append(reinforce_gradient(theta, ep, gamma))
        est["baseline"].append(reinforce_gradient(theta, ep, gamma, V))
    out = {"J": J, "grad_norm": float(np.linalg.norm(g_exact))}
    for k, v in est.items():
        v = np.array(v)
        mean = v.mean(0)
        var = float(v.var(0, ddof=1).sum())
        out[k] = {"rel_err_mean": float(np.linalg.norm(mean - g_exact) / np.linalg.norm(g_exact)), "variance": var,
                  "rel_err_predicted": math.sqrt(var / episodes) / float(np.linalg.norm(g_exact))}
    out["variance_ratio"] = out["plain"]["variance"] / out["baseline"]["variance"]
    # finite-difference check of the exact gradient on one parameter
    h = 1e-6
    t2 = theta.copy()
    t2[6, 0] += h
    out["fd_check"] = (exact_policy_gradient(t2, gamma)[0] - J) / h - g_exact[6, 0]
    return out


# ---------------------------------------------- 3. PPO against plain policy gradient on a bandit
BANDIT = np.array([0.30, 0.50, 0.55])          # success probabilities of three actions


def bandit_policy_experiment(method: str, iterations: int = 60, batch: int = 32, epochs: int = 10, lr: float = 0.5,
                             eps: float = 0.2, runs: int = 300, seed: int = 0) -> dict:
    """Softmax policy over three Bernoulli arms, logits start at 0. Each iteration samples `batch` actions; advantage =
    reward minus the batch mean. "pg1": one gradient-ascent step per batch; "pg_epochs": `epochs` steps on the same batch
    with the unclipped ratio objective; "ppo": `epochs` steps with the clipped objective. Returns the exact expected
    reward after the last iteration (mean over runs), the share of runs whose most likely arm is not the best, and the
    mean KL(old || new) per iteration."""
    rng = np.random.default_rng(seed)
    best = BANDIT.argmax()
    finals, wrong, kls = [], 0, []
    for _ in range(runs):
        th = np.zeros(3)
        for _ in range(iterations):
            p_old = np.exp(th - th.max())
            p_old /= p_old.sum()
            a = rng.choice(3, size=batch, p=p_old)
            r = (rng.random(batch) < BANDIT[a]).astype(float)
            adv = r - r.mean()
            steps = 1 if method == "pg1" else epochs
            for _ in range(steps):
                p = np.exp(th - th.max())
                p /= p.sum()
                ratio = p[a] / p_old[a]
                if method == "ppo":
                    active = ((adv > 0) & (ratio < 1 + eps)) | ((adv < 0) & (ratio > 1 - eps))
                else:
                    active = np.ones(batch, bool)
                g = np.zeros(3)
                for i in np.flatnonzero(active):
                    dlog = -p.copy()
                    dlog[a[i]] += 1.0
                    g += ratio[i] * adv[i] * dlog
                th = th + lr * g / batch
            p_new = np.exp(th - th.max())
            p_new /= p_new.sum()
            kls.append(float(np.sum(p_old * np.log(p_old / p_new))))
        p = np.exp(th - th.max())
        p /= p.sum()
        finals.append(float(p @ BANDIT))
        wrong += int(p.argmax() != best)
    return {"final": float(np.mean(finals)), "wrong": wrong / runs, "kl": float(np.mean(kls)),
            "kl_max": float(np.max(kls))}


# ---------------------------------------------- 4. offline RL: extrapolation error
def offline_experiment(n_transitions: int = 2000, seeds: int = 20, gamma: float = 0.9, init_scale: float = 5.0,
                       seed: int = 0) -> dict:
    """Data from a behaviour policy on the 3x3 gridworld that only ever moves north or east (each with probability 1/2).
    Behaviour cloning recovers that policy. Fitted Q-iteration on the data with unseen (s, a) pairs left at a random
    initial value N(0, init_scale^2) (naive) or excluded from the max (pessimistic). Returns exact values (mean over
    live squares) of: the optimal policy, the behaviour policy, and the greedy policies of both offline methods, over
    seeds."""
    P, R = mdp.gridworld()
    V_star, _, _ = mdp.value_iteration(P, R, gamma)
    live = [s for s in range(9) if s not in (2, 5)]
    names = list(mdp.MOVES)
    allowed = [names.index("N"), names.index("E")]
    pi_b = np.zeros((9, 4))
    pi_b[:, allowed] = 0.5
    P_b = sum(pi_b[:, a:a + 1] * P[a] for a in range(4))
    r_b = sum(pi_b[:, a] * R[a] for a in range(4))
    V_b = np.linalg.solve(np.eye(9) - gamma * P_b, r_b)
    from aiguide.model_free import Grid
    res = {"naive": [], "pessimistic": [], "naive_overestimate": []}
    for k in range(seeds):
        rng = np.random.default_rng(seed + k)
        env = Grid(rng)
        data = []
        for _ in range(n_transitions):
            s = live[int(rng.integers(len(live)))]
            a = int(rng.choice(allowed))
            s2, r, done = env.step(s, a)
            data.append((s, a, r, s2, done))
        seen = np.zeros((9, 4), bool)
        sums = np.zeros((9, 4))
        cnt = np.zeros((9, 4))
        for s, a, r, s2, d in data:
            seen[s, a] = True
            cnt[s, a] += 1
        init = rng.normal(0, init_scale, (9, 4))
        for mode in ("naive", "pessimistic"):
            Q = np.where(seen, 0.0, init if mode == "naive" else -np.inf)
            Q[[2, 5]] = 0.0
            for _ in range(200):
                target = np.zeros((9, 4))
                V = Q.max(1)
                V[[2, 5]] = 0.0
                for s, a, r, s2, d in data:
                    target[s, a] += r + (0.0 if d else gamma * V[s2])
                Q = np.where(seen, target / np.maximum(cnt, 1), Q)
            pol = Q.argmax(1)
            Vp = mdp.evaluate(P, R, pol, gamma)
            res[mode].append(float(Vp[live].mean()))
            if mode == "naive":
                res["naive_overestimate"].append(float((Q.max(1) - Vp)[live].mean()))
    return {"optimal": float(V_star[live].mean()), "behaviour": float(V_b[live].mean()),
            **{k: float(np.mean(v)) for k, v in res.items()}, "naive_min": float(np.min(res["naive"]))}


# ---------------------------------------------- 5. the KL-regularized objective of LLM fine-tuning
def kl_example(pi_ref=(0.5, 0.3, 0.2), reward=(1.0, 2.0, 0.0), betas=(0.1, 1.0, 10.0)) -> dict:
    pi_ref, reward = np.array(pi_ref), np.array(reward)
    out = {}
    for b in betas:
        p = kl_regularized_optimum(pi_ref, reward, b)
        out[b] = {"pi": p.tolist(), "reward": float(p @ reward), "kl": float(np.sum(p * np.log(p / pi_ref)))}
    out["ref_reward"] = float(pi_ref @ reward)
    return out


# ---------------------------------------------- 6. reward hacking by careless shaping
def shaping_experiment(gamma: float = 0.9) -> dict:
    """3x3 gridworld. Proxy 1: +2 for every move ending next to the goal ((0, 1) or (1, 1)): the agent can collect it
    forever instead of entering the goal. Proxy 2: potential-based shaping F = gamma Phi(s') - Phi(s), Phi = -2 x
    (Manhattan distance to the goal). Returns, for each reward, the optimal policy's exact value under the TRUE reward
    from the start square and whether it ever reaches the goal."""
    P, R = mdp.gridworld()
    V_true, pol_true, _ = mdp.value_iteration(P, R, gamma)
    near = {1: 2.0, 4: 2.0}
    R1 = []
    for a in range(4):
        add = sum(P[a][:, t] * v for t, v in near.items())
        add[[2, 5]] = 0.0
        R1.append(R[a] + add)
    _, pol1, _ = mdp.value_iteration(P, R1, gamma)
    phi = np.array([-2.0 * (abs(s // 3 - 0) + abs(s % 3 - 2)) for s in range(9)])
    phi[[2, 5]] = 0.0                                        # terminal potential 0
    R2 = []
    for a in range(4):
        add = gamma * P[a] @ phi - phi
        add[[2, 5]] = 0.0
        R2.append(R[a] + add)
    _, pol2, _ = mdp.value_iteration(P, R2, gamma)
    ev = lambda pol: mdp.evaluate(P, R, pol, gamma)
    names = list(mdp.MOVES)
    return {"true": float(ev(pol_true)[6]), "proxy": float(ev(pol1)[6]), "potential": float(ev(pol2)[6]),
            "proxy_policy": [names[a] for a in pol1], "potential_same": bool(np.allclose(ev(pol2), ev(pol_true))),
            "loop_value": 2 * gamma / (1 - gamma)}


def bandit_table(lrs=(1.0, 2.0, 4.0), runs: int = 300) -> dict:
    """The three methods at three step sizes."""
    return {lr: {m: bandit_policy_experiment(m, lr=lr, runs=runs) for m in ("pg1", "pg_epochs", "ppo")} for lr in lrs}


def dqn_summary() -> dict:
    """Per variant: mean value error, mean greedy value over seeds, and the number of seeds whose greedy policy is
    optimal (value within 1e-6 of V*)."""
    t = dqn_table()
    return {v: {"mean_err": float(np.mean(r["mean_err"])), "greedy": float(np.mean(r["greedy_value"])),
                "optimal_seeds": int(sum(abs(g - o) < 1e-6 for g, o in zip(r["greedy_value"], r["optimal_value"]))),
                "per_seed": [round(g, 3) for g in r["greedy_value"]]}
            for v, r in t.items()}
