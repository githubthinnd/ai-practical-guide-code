"""Probabilistic reasoning and decision making (chapter: Probabilistic Reasoning and Decision Making).

Every experiment has a known answer. The Bayesian network, the hidden Markov model and the maintenance problems are
fully specified, so exact posteriors, exact expected utilities and exact optimal policies are computed by enumeration,
variable elimination and dynamic programming; sampling and simulation are then compared with those exact values. All
probabilities and costs are illustrative assumptions stated in the chapter. Requires numpy.
"""
from itertools import product

import numpy as np


# ---------------------------------------------- listings
def joint_prob(net, x):
    """Probability of a full assignment x (dict var -> 0/1)
    in a network {var: (parents, cpt)}, where cpt[parent
    values] = P(var = 1 | parents)."""
    p = 1.0
    for v, (parents, cpt) in net.items():
        p1 = cpt[tuple(x[u] for u in parents)]
        p *= p1 if x[v] else 1 - p1
    return p


def multiply(f, g):
    """Product of two factors (variables, table)."""
    fv, ft = f
    gv, gt = g
    vs = fv + tuple(v for v in gv if v not in fv)
    table = {}
    for xs in product((0, 1), repeat=len(vs)):
        x = dict(zip(vs, xs))
        a = ft[tuple(x[v] for v in fv)]
        b = gt[tuple(x[v] for v in gv)]
        table[xs] = a * b
    return vs, table


def sum_out(f, var):
    """Sum a variable out of a factor."""
    fv, ft = f
    i = fv.index(var)
    table = {}
    for xs, p in ft.items():
        key = xs[:i] + xs[i + 1:]
        table[key] = table.get(key, 0.0) + p
    return fv[:i] + fv[i + 1:], table


def likelihood_weighting(net, order, query, evidence, n, rng):
    """Estimate P(query = 1 | evidence): sample non-evidence
    variables from their CPTs in topological order, fix the
    evidence and weight each sample by its likelihood."""
    num = den = 0.0
    for _ in range(n):
        x, w = {}, 1.0
        for v in order:
            parents, cpt = net[v]
            p1 = cpt[tuple(x[u] for u in parents)]
            if v in evidence:
                x[v] = evidence[v]
                w *= p1 if x[v] else 1 - p1
            else:
                x[v] = int(rng.random() < p1)
        num += w * x[query]
        den += w
    return num / den


def forward(pi, T, E, obs):
    """Filtered P(state_t | obs_1..t) for every t, rescaled
    at every step so that it never underflows."""
    out, alpha = [], pi * E[:, obs[0]]
    for t, o in enumerate(obs):
        if t:
            alpha = (alpha @ T) * E[:, o]
        alpha = alpha / alpha.sum()
        out.append(alpha)
    return np.array(out)


def viterbi(pi, T, E, obs):
    """Most probable state sequence, in log space."""
    with np.errstate(divide="ignore"):
        lT, lE = np.log(T), np.log(E)
        d = np.log(pi) + lE[:, obs[0]]
    back = []
    for o in obs[1:]:
        s = d[:, None] + lT
        back.append(s.argmax(0))
        d = s.max(0) + lE[:, o]
    path = [int(d.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    return path[::-1]


def value_of_information(prior, util, sens, spec):
    """Expected value of perfect and of sample information for
    a binary state. util[a] = (utility if state = 1, utility
    if state = 0); the test has the given sensitivity and
    specificity."""
    def best(p):
        return max(p * u1 + (1 - p) * u0
                   for u1, u0 in util.values())
    base = best(prior)
    perfect = prior * max(u[0] for u in util.values())
    perfect += (1 - prior) * max(u[1] for u in util.values())
    pos = sens * prior + (1 - spec) * (1 - prior)
    post_pos = sens * prior / pos
    post_neg = (1 - sens) * prior / (1 - pos)
    sample = pos * best(post_pos) + (1 - pos) * best(post_neg)
    return perfect - base, sample - base


def backward_induction(P, C, H):
    """Optimal H-step policy. P[a] is the transition matrix and
    C[a] the immediate cost vector of action a (inf where the
    action is not allowed). Returns the expected cost-to-go
    from every state and the action per step and state."""
    V = np.zeros(P[0].shape[0])
    policy = []
    for _ in range(H):
        Q = np.array([C[a] + P[a] @ V for a in range(len(P))])
        policy.append(Q.argmin(0))
        V = Q.min(0)
    return V, policy[::-1]


# ---------------------------------------------- 1. the incident network
# U upstream data source broken, D faulty deployment, F feature pipeline corrupted, A quality alert, L latency alert
NET = {"U": ((), {(): 0.05}),
       "D": ((), {(): 0.02}),
       "F": (("U",), {(1,): 0.9, (0,): 0.05}),
       "A": (("F", "D"), {(1, 1): 0.98, (1, 0): 0.8, (0, 1): 0.6, (0, 0): 0.03}),
       "L": (("D",), {(1,): 0.7, (0,): 0.01})}
ORDER = ("U", "D", "F", "A", "L")


def enumerate_query(net, query, evidence):
    """Exact P(query = 1 | evidence) by summing the full joint over every hidden assignment; also the number of
    multiplications (one per variable per assignment)."""
    hidden = [v for v in net if v not in evidence and v != query]
    num = den = 0.0
    mults = 0
    for q in (0, 1):
        for xs in product((0, 1), repeat=len(hidden)):
            x = {**evidence, query: q, **dict(zip(hidden, xs))}
            p = joint_prob(net, x)
            mults += len(net)
            den += p
            num += p * q
    return num / den, mults


def cpt_factor(net, v):
    parents, cpt = net[v]
    vs = parents + (v,)
    return vs, {xs: (cpt[xs[:-1]] if xs[-1] else 1 - cpt[xs[:-1]]) for xs in product((0, 1), repeat=len(vs))}


def restrict(f, evidence):
    fv, ft = f
    keep = [i for i, v in enumerate(fv) if v not in evidence]
    table = {}
    for xs, p in ft.items():
        if all(xs[i] == evidence[v] for i, v in enumerate(fv) if v in evidence):
            table[tuple(xs[i] for i in keep)] = p
    return tuple(fv[i] for i in keep), table


def variable_elimination(net, query, evidence, order):
    """Exact P(query = 1 | evidence) by variable elimination in the given order of hidden variables; also the number
    of multiplications (one per entry of every product table)."""
    factors = [restrict(cpt_factor(net, v), evidence) for v in net]
    mults = 0
    for var in order:
        touch = [f for f in factors if var in f[0]]
        factors = [f for f in factors if var not in f[0]]
        g = touch[0]
        for f in touch[1:]:
            g = multiply(g, f)
            mults += len(g[1])
        factors.append(sum_out(g, var))
    g = factors[0]
    for f in factors[1:]:
        g = multiply(g, f)
        mults += len(g[1])
    total = g[1][(0,)] + g[1][(1,)]
    return g[1][(1,)] / total, mults


QUERIES = {"D|A": ("D", {"A": 1}), "D|A,L": ("D", {"A": 1, "L": 1}), "U|A": ("U", {"A": 1}),
           "U|A,L": ("U", {"A": 1, "L": 1}), "U": ("U", {})}


def incident_queries() -> dict:
    """Exact posteriors of the incident network by enumeration, checked against variable elimination."""
    out = {}
    for k, (q, ev) in QUERIES.items():
        exact, _ = enumerate_query(NET, q, ev)
        order = [v for v in ORDER if v != q and v not in ev]
        ve, _ = variable_elimination(NET, q, ev, order)
        out[k] = {"enum": exact, "ve": ve}
    out["p_A"] = sum(joint_prob(NET, dict(zip(ORDER, xs))) for xs in product((0, 1), repeat=5) if xs[3] == 1)
    out["p_AL"] = sum(joint_prob(NET, dict(zip(ORDER, xs))) for xs in product((0, 1), repeat=5)
                      if xs[3] == 1 and xs[4] == 1)
    out["p_F"] = 0.05 * 0.9 + 0.95 * 0.05
    return out


def independence_checks(n: int = 400_000, seed: int = 0) -> dict:
    """Marginal and conditional dependence between the two causes U and D, exactly and from forward samples:
    P(U=1), P(U=1 | D=1) (independent), P(U=1 | A=1), P(U=1 | A=1, D=1) (explaining away)."""
    rng = np.random.default_rng(seed)
    S = forward_samples(n, rng)
    U, D, A = S["U"], S["D"], S["A"]
    exact = {"U": enumerate_query(NET, "U", {})[0], "U|D": enumerate_query(NET, "U", {"D": 1})[0],
             "U|A": enumerate_query(NET, "U", {"A": 1})[0], "U|A,D": enumerate_query(NET, "U", {"A": 1, "D": 1})[0]}
    sim = {"U": U.mean(), "U|D": U[D == 1].mean(), "U|A": U[A == 1].mean(), "U|A,D": U[(A == 1) & (D == 1)].mean()}
    return {"exact": exact, "sim": {k: float(v) for k, v in sim.items()}}


def forward_samples(n, rng, net=NET, order=ORDER):
    """n joint samples (vectorised forward sampling), as a dict of 0/1 arrays."""
    S = {}
    for v in order:
        parents, cpt = net[v]
        p1 = np.zeros(n)
        for key, val in cpt.items():
            mask = np.ones(n, bool)
            for u, b in zip(parents, key):
                mask &= S[u] == b
            p1[mask] = val
        S[v] = (rng.random(n) < p1).astype(int)
    return S


def parameter_counts(net=NET) -> dict:
    return {"joint": 2 ** len(net) - 1, "network": sum(len(cpt) for _, cpt in net.values())}


# ---------------------------------------------- 1b. learning: structure saves data
def _true_joint():
    return np.array([joint_prob(NET, dict(zip(ORDER, xs))) for xs in product((0, 1), repeat=5)])


def _fit_network(S, net_structure, alpha=0.5):
    """CPTs estimated from samples with pseudo-count alpha (per value), for the given parent sets."""
    net = {}
    for v, parents in net_structure.items():
        cpt = {}
        for key in product((0, 1), repeat=len(parents)):
            mask = np.ones(len(S[v]), bool)
            for u, b in zip(parents, key):
                mask &= S[u] == b
            cpt[key] = (S[v][mask].sum() + alpha) / (mask.sum() + 2 * alpha)
        net[v] = (parents, cpt)
    return net


def learning_experiment(sizes=(100, 1000, 10000), reps: int = 200, seed: int = 0) -> dict:
    """Mean KL(true || estimate) over `reps` data sets of each size for: the full joint table (31 parameters), the
    network with the true structure (10 parameters) and a network missing the edge D -> A (8 parameters); all with
    pseudo-count 0.5. Also the asymptotic value k / (2N) for the two correctly specified models."""
    rng = np.random.default_rng(seed)
    p = _true_joint()
    true_struct = {v: NET[v][0] for v in ORDER}
    wrong_struct = {**true_struct, "A": ("F",)}
    idx = np.array([1 << (4 - i) for i in range(5)])
    rows = []
    for N in sizes:
        kl = {"joint": [], "network": [], "wrong": []}
        for _ in range(reps):
            S = forward_samples(N, rng)
            cells = np.stack([S[v] for v in ORDER], 1) @ idx
            q = (np.bincount(cells, minlength=32) + 0.5) / (N + 16)
            kl["joint"].append(float(np.sum(p * np.log(p / q))))
            for name, st in (("network", true_struct), ("wrong", wrong_struct)):
                net = _fit_network(S, st)
                q = np.array([joint_prob(net, dict(zip(ORDER, xs))) for xs in product((0, 1), repeat=5)])
                kl[name].append(float(np.sum(p * np.log(p / q))))
        rows.append({"N": N, **{k: float(np.mean(v)) for k, v in kl.items()},
                     "joint_asym": 31 / (2 * N), "network_asym": 10 / (2 * N)})
    # the floor of the wrong structure: KL to its best approximation (population CPT of A given F)
    pf = {f: sum(p[i] for i, xs in enumerate(product((0, 1), repeat=5)) if xs[2] == f) for f in (0, 1)}
    pa = {f: sum(p[i] for i, xs in enumerate(product((0, 1), repeat=5)) if xs[2] == f and xs[3] == 1) / pf[f]
          for f in (0, 1)}
    best = {**{v: NET[v] for v in ORDER}, "A": (("F",), {(0,): pa[0], (1,): pa[1]})}
    q = np.array([joint_prob(best, dict(zip(ORDER, xs))) for xs in product((0, 1), repeat=5)])
    return {"rows": rows, "wrong_floor": float(np.sum(p * np.log(p / q)))}


# ---------------------------------------------- 2. exact and approximate inference
def chain_net(n: int, stay: float = 0.9, start: float = 0.5) -> dict:
    """A chain X1 -> X2 -> ... -> Xn of binary variables: P(X1=1) = start, P(X_{i+1} = X_i) = stay."""
    net = {"X1": ((), {(): start})}
    for i in range(2, n + 1):
        net[f"X{i}"] = ((f"X{i-1}",), {(1,): stay, (0,): 1 - stay})
    return net


def elimination_cost(sizes=(5, 10, 15, 20)) -> list:
    """Multiplications to compute P(Xn = 1 | X1 = 1) on the chain by enumeration and by variable elimination (in chain
    order), and the two answers against the closed form 1/2 + (2 stay - 1)^(n-1) / 2."""
    rows = []
    for n in sizes:
        net = chain_net(n)
        q, ev = f"X{n}", {"X1": 1}
        order = [f"X{i}" for i in range(2, n)]
        pe, me = enumerate_query(net, q, ev)
        pv, mv = variable_elimination(net, q, ev, order)
        rows.append({"n": n, "enum": me, "ve": mv, "p_enum": pe, "p_ve": pv, "closed": 0.5 + 0.8 ** (n - 1) / 2})
    return rows


def rejection_sampling(n, rng, query, evidence):
    """Forward-sample n joint samples and keep those consistent with the evidence."""
    S = forward_samples(n, rng)
    keep = np.ones(n, bool)
    for v, b in evidence.items():
        keep &= S[v] == b
    k = int(keep.sum())
    return (float(S[query][keep].mean()) if k else float("nan")), k


def sampling_experiment(sizes=(1000, 10000), reps: int = 300, seed: int = 0) -> dict:
    """Estimate P(U = 1 | A = 1, L = 1) by rejection sampling and likelihood weighting, `reps` times per sample size:
    root mean squared error against the exact answer, mean number of samples kept by rejection, and the
    rejection-sampling standard error predicted from the acceptance rate, sqrt(p (1 - p) / (n P(e)))."""
    rng = np.random.default_rng(seed)
    ev = {"A": 1, "L": 1}
    exact, _ = enumerate_query(NET, "U", ev)
    pe = incident_queries()["p_AL"]
    rows = []
    for n in sizes:
        rej, kept, lw = [], [], []
        for _ in range(reps):
            e, k = rejection_sampling(n, rng, "U", ev)
            rej.append(e)
            kept.append(k)
            lw.append(likelihood_weighting(NET, ORDER, "U", ev, n, rng))
        rej = np.array(rej)
        ok = ~np.isnan(rej)
        rows.append({"n": n, "rej_rmse": float(np.sqrt(np.mean((rej[ok] - exact) ** 2))), "rej_failed": int((~ok).sum()),
                     "kept": float(np.mean(kept)), "lw_rmse": float(np.sqrt(np.mean((np.array(lw) - exact) ** 2))),
                     "rej_predicted": float(np.sqrt(exact * (1 - exact) / (n * pe)))})
    return {"exact": exact, "p_e": pe, "rows": rows}


# ---------------------------------------------- 3. Markov chains and HMMs: machine health from vibration
STATES = ("good", "worn", "failed")
T_RUN = np.array([[0.95, 0.05, 0.0], [0.0, 0.9, 0.1], [0.5, 0.0, 0.5]])     # a failed machine is repaired w.p. 0.5
EMIT = np.array([[0.8, 0.15, 0.05], [0.2, 0.6, 0.2], [0.05, 0.25, 0.7]])     # vibration low / medium / high
PI0 = np.array([0.9, 0.1, 0.0])


def stationary(T=T_RUN) -> np.ndarray:
    """Stationary distribution: the left eigenvector of T for eigenvalue 1, normalised."""
    w, v = np.linalg.eig(T.T)
    s = np.real(v[:, np.argmin(np.abs(w - 1))])
    return s / s.sum()


def simulate_hmm(n: int, seed: int = 0, T=T_RUN, E=EMIT, pi=PI0):
    rng = np.random.default_rng(seed)
    s = np.empty(n, int)
    o = np.empty(n, int)
    s[0] = rng.choice(3, p=pi)
    cum_t, cum_e = T.cumsum(1), E.cumsum(1)
    u, w = rng.random(n), rng.random(n)
    for t in range(n):
        if t:
            s[t] = int(np.searchsorted(cum_t[s[t - 1]], u[t], side="right"))
        o[t] = int(np.searchsorted(cum_e[s[t]], w[t], side="right"))
    return s, o


def smooth(pi, T, E, obs):
    """Forward-backward posterior P(state_t | all observations)."""
    f = forward(pi, T, E, obs)
    b = np.ones(len(pi))
    out = np.empty_like(f)
    for t in range(len(obs) - 1, -1, -1):
        g = f[t] * b
        out[t] = g / g.sum()
        b = T @ (E[:, obs[t]] * b)
        b = b / b.sum()
    return out


def hmm_experiment(n: int = 100_000, seed: int = 0) -> dict:
    """On a simulated run of n steps: stationary distribution (exact vs visit frequencies); per-step accuracy of the
    state estimate from the current reading alone, filtering, smoothing and Viterbi; impossible transitions in the
    smoothing-argmax and Viterbi sequences; calibration of the filtered P(failed); and the step at which the unscaled
    forward probability underflows to 0."""
    s, o = simulate_hmm(n, seed)
    st = stationary()
    freq = np.bincount(s, minlength=3) / n
    emit_only = EMIT[:, o].argmax(0)
    f = forward(PI0, T_RUN, EMIT, o)
    sm = smooth(PI0, T_RUN, EMIT, o)
    vit = np.array(viterbi(PI0, T_RUN, EMIT, o))
    imp = lambda path: int(np.sum(T_RUN[path[:-1], path[1:]] == 0))
    pf = f[:, 2]
    bins = np.minimum((pf * 10).astype(int), 9)
    calib = [(float(pf[bins == b].mean()), float((s[bins == b] == 2).mean()), int((bins == b).sum()))
             for b in range(10) if (bins == b).sum() >= 200]
    ece = sum(abs(p - a) * k for p, a, k in calib) / sum(k for _, _, k in calib)
    alpha, under = PI0 * EMIT[:, o[0]], None
    for t in range(1, n):
        alpha = (alpha @ T_RUN) * EMIT[:, o[t]]
        if alpha.sum() == 0:
            under = t + 1
            break
    return {"stationary": st.tolist(), "freq": freq.tolist(),
            "acc": {"emission": float((emit_only == s).mean()), "filter": float((f.argmax(1) == s).mean()),
                    "smooth": float((sm.argmax(1) == s).mean()), "viterbi": float((vit == s).mean())},
            "impossible": {"emission": imp(emit_only), "smooth": imp(sm.argmax(1)), "viterbi": imp(vit)},
            "calibration": calib, "ece": float(ece), "underflow_step": under}


def forward_example() -> dict:
    """The worked examples: three readings 'high' from PI0. Filtering for two steps, then the Viterbi scores
    delta_t(j) = max_i delta_{t-1}(i) T[i, j] E[j, high] with their back-pointers, the best path and the filtered
    distribution at step 3."""
    a1 = PI0 * EMIT[:, 2]
    p1 = a1 / a1.sum()
    pred = p1 @ T_RUN
    a2 = pred * EMIT[:, 2]
    deltas, backs = [a1], []
    for _ in range(2):
        s = deltas[-1][:, None] * T_RUN
        backs.append(s.argmax(0).tolist())
        deltas.append(s.max(0) * EMIT[:, 2])
    return {"a1": a1.tolist(), "p1": p1.tolist(), "pred": pred.tolist(), "a2": a2.tolist(),
            "p2": (a2 / a2.sum()).tolist(), "deltas": [d.tolist() for d in deltas], "backs": backs,
            "viterbi": viterbi(PI0, T_RUN, EMIT, [2, 2, 2]), "p3": forward(PI0, T_RUN, EMIT, [2, 2, 2])[-1].tolist()}


# ---------------------------------------------- 4. decision theory and the value of information
UTIL = {"maintain": (-10.0, -10.0), "run": (-40.0, 0.0)}     # (utility if worn, utility if good), thousand dollars
PRIOR, SENS, SPEC = 0.3, 0.9, 0.8


def decision_example() -> dict:
    """Expected utilities, posteriors and the values of information of the maintenance decision."""
    eu = {a: PRIOR * u1 + (1 - PRIOR) * u0 for a, (u1, u0) in UTIL.items()}
    pos = SENS * PRIOR + (1 - SPEC) * (1 - PRIOR)
    evpi, evsi = value_of_information(PRIOR, UTIL, SENS, SPEC)
    return {"eu": eu, "p_pos": pos, "post_pos": SENS * PRIOR / pos, "post_neg": (1 - SENS) * PRIOR / (1 - pos),
            "evpi": evpi, "evsi": evsi}


def decision_sim(n: int = 1_000_000, seed: int = 0) -> dict:
    """Mean realised utility over n machines for: always maintain, always run, the best action without the test, the
    test-based policy (maintain iff positive), and perfect information."""
    rng = np.random.default_rng(seed)
    worn = rng.random(n) < PRIOR
    pos = np.where(worn, rng.random(n) < SENS, rng.random(n) >= SPEC)
    u = lambda act_maintain: np.where(act_maintain, -10.0, np.where(worn, -40.0, 0.0))
    return {"maintain": float(u(np.ones(n, bool)).mean()), "run": float(u(np.zeros(n, bool)).mean()),
            "test": float(u(pos).mean()), "perfect": float(u(worn).mean())}


def voi_curve(priors=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """EVPI and EVSI of the test as functions of the prior."""
    pts = [(p, *value_of_information(p, UTIL, SENS, SPEC)) for p in priors]
    return {"evpi": [(p, round(a, 2)) for p, a, _ in pts], "evsi": [(p, round(b, 2)) for p, _, b in pts]}


def certainty_equivalent(R: float = 50.0) -> dict:
    """Exponential utility u(x) = -exp(-x / R) (x in thousand dollars, risk tolerance R): expected utility and certainty
    equivalent of a lottery losing 100 with probability 0.1, against a sure loss of 10."""
    import math
    eu = 0.9 * -1.0 + 0.1 * -math.exp(100 / R)
    return {"eu_lottery": eu, "ce": -R * math.log(0.9 + 0.1 * math.exp(100 / R)), "e100": math.exp(100 / R),
            "eu_sure": -math.exp(10 / R)}


# ---------------------------------------------- 5. from one decision to a sequence of decisions
# states good, worn, failed; actions 0 run, 1 maintain, 2 repair (failed only)
P_ACT = [np.array([[0.9, 0.1, 0.0], [0.0, 0.8, 0.2], [0.0, 0.0, 1.0]]),
         np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
         np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])]
INF = float("inf")
C_ACT = [np.array([0.0, 5.0, INF]), np.array([15.0, 15.0, INF]), np.array([INF, INF, 60.0])]
HORIZON = 24


def evaluate_policy(policy, H=HORIZON, P=P_ACT, C=C_ACT) -> np.ndarray:
    """Expected total cost over H steps of a (stationary or per-step) policy, from every state."""
    V = np.zeros(3)
    for t in range(H - 1, -1, -1):
        a = policy[t] if isinstance(policy, list) else policy
        V = np.array([C[a[s]][s] + P[a[s]][s] @ V for s in range(3)])
    return V


def simulate_policy(policy, n: int = 200_000, H=HORIZON, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    s = np.zeros(n, int)
    cost = np.zeros(n)
    cum = [p.cumsum(1) for p in P_ACT]
    for t in range(H):
        a = (policy[t] if isinstance(policy, list) else policy)[s]
        cost += np.choose(a, [C_ACT[0][s], C_ACT[1][s], C_ACT[2][s]])
        u = rng.random(n)
        nxt = np.empty(n, int)
        for act in range(3):
            m = a == act
            nxt[m] = (u[m][:, None] > cum[act][s[m]]).sum(1)
        s = nxt
    return float(cost.mean())


def sequential_experiment() -> dict:
    """Myopic policy (cheapest immediate expected cost), always-maintain-when-worn and the optimal policy from
    backward induction: expected 24-step cost from a good machine, exact and simulated."""
    myopic = np.array([0, 0, 2])                       # run when good or worn (5 < 15), repair when failed
    maintain_worn = np.array([0, 1, 2])
    V, pol = backward_induction(P_ACT, C_ACT, HORIZON)
    out = {"optimal_first": pol[0].tolist(), "optimal_last": pol[-1].tolist(), "V_opt": V.tolist(),
           "switch": [t for t in range(HORIZON) if pol[t][1] != pol[0][1]]}
    for name, p in (("myopic", myopic), ("maintain_worn", maintain_worn), ("optimal", pol)):
        out[name] = {"exact": float(evaluate_policy(p)[0]), "sim": simulate_policy(p)}
    return out
