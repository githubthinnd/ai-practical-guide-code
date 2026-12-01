"""Worked answers to the [C] exercises of the part "Getting Started and Computational Foundations" (Appendix E).

Each function reproduces numbers printed in book/appendices/solutions/foundations/{vi,en}.tex, reusing the chapter
modules (landscape, scientific, cs_foundations).
"""
import math
import random

from aiguide import cs_foundations as CS, landscape as L, scientific as SC


# ---------------------------------------------- ai-landscape:c2, c3
def base_rate_c2(sens: float = 0.99, spec: float = 0.95, target: float = 0.5, prevalence: float = 0.01) -> dict:
    """PPV at prevalence 0.1% and 10%, and the specificity at which PPV reaches `target` at `prevalence`."""
    out = {p: {"tp": sens * p, "fp": (1 - spec) * (1 - p), "ppv": L.ppv(sens, spec, p)} for p in (0.001, 0.1)}
    # PPV = target  <=>  sens p = target / (1 - target) (1 - spec) (1 - p)
    fpr = sens * prevalence * (1 - target) / (target * (1 - prevalence))
    out["spec_needed"] = 1 - fpr
    return out


def campaign_c3(success: float = 0.1) -> dict:
    r = L.campaign_profit(success=success)
    return {"per_call_model": 0.30 * success * 300 - 5, "per_call_random": 0.10 * success * 300 - 5, **r}


# ---------------------------------------------- python-scientific:c1, c2
def strides_c1(shape=(64, 3, 32, 32), dtype="float32") -> dict:
    import numpy as np
    a = np.zeros(shape, dtype=dtype)
    t = a.transpose(0, 2, 3, 1)
    return {"nbytes": a.nbytes, "strides": a.strides, "t_shape": t.shape, "t_strides": t.strides,
            "shares": bool(np.shares_memory(a, t)), "t_contiguous": bool(t.flags["C_CONTIGUOUS"]),
            "t_base_is_a": t.base is a}


def lse_c2(xs=(-500.0, -501.0, -502.0)) -> dict:
    """Stable log-sum-exp and softmax; what the direct formula gives in float64 and in float32."""
    import numpy as np
    m = max(xs)
    shifted = [math.exp(x - m) for x in xs]
    with np.errstate(all="ignore"):
        e32 = np.exp(np.array(xs, dtype=np.float32))
        direct32_lse = float(np.log(e32.sum()))
        direct32_soft = (e32 / e32.sum()).tolist()
    e64 = [math.exp(x) for x in xs]
    return {"shifted": shifted, "sum": sum(shifted), "lse": SC.logsumexp(list(xs)), "softmax": SC.softmax(list(xs)),
            "exp_m500": math.exp(-500), "direct64_lse": math.log(sum(e64)),
            "direct64_soft": [v / sum(e64) for v in e64], "direct32_lse": direct32_lse, "direct32_soft": direct32_soft,
            "float32_tiny": float(np.finfo(np.float32).smallest_subnormal), "exp_m746": math.exp(-746)}


# ---------------------------------------------- cs-foundations:c1, c2, c3
CHAIN_C1 = (50, 10, 40, 30, 5)
ORDERS_C1 = {"((AB)C)D": (((0, 1), 2), 3), "(A(BC))D": ((0, (1, 2)), 3), "(AB)(CD)": ((0, 1), (2, 3)),
             "A((BC)D)": (0, ((1, 2), 3)), "A(B(CD))": (0, (1, (2, 3)))}


def chain_c1() -> dict:
    return {k: CS.chain_flops(CHAIN_C1, o) for k, o in ORDERS_C1.items()}


def amdahl_c2(serial: float = 0.05, cores=(4, 16, 64), n: int = 16, target: float = 12.0) -> dict:
    p = 1 - serial
    # 1 / (s + (1 - s) / n) >= target  <=>  s <= (1 / target - 1 / n) / (1 - 1 / n)
    s_max = (1 / target - 1 / n) / (1 - 1 / n)
    return {"speedup": {c: CS.amdahl(p, c) for c in cores}, "limit": 1 / serial, "serial_max": s_max,
            "check": CS.amdahl(1 - s_max, n)}


def intensity_c3(n: int = 4096, P: float = 1e13, W: float = 1e12, nbytes: int = 4) -> dict:
    dot = 2 * n / (2 * nbytes * n)                     # 2n FLOPs over two vectors read
    mat = 2 * n ** 3 / (3 * nbytes * n ** 2)           # read A, B, write C once each
    ridge = P / W
    return {"dot": dot, "matmul": mat, "ridge": ridge, "dot_rate": min(P, W * dot), "matmul_rate": min(P, W * mat)}


# ============================================== [N] exercises (Appendix E, advanced)
# ---------------------------------------------- ai-landscape:n1  exact performance of the reflex agent
def reflex_relative_chain(p: float):
    """The reflex agent's vacuum world seen from the agent: state (dirt here, dirt on the other square), ordered
    (0, 0), (0, 1), (1, 0), (1, 1). Returns the 4 x 4 transition matrix (rows sum to 1)."""
    q = 1 - p
    free = [q * q, q * p, p * q, p * p]                  # both squares clean after the action, each re-dirties w.p. p
    return [free, [0.0, 0.0, q, p], free, [0.0, q, 0.0, p]]


def reflex_stationary_closed(p: float) -> dict:
    """Closed-form stationary distribution and long-run number of clean squares of the reflex agent."""
    D = 1 - p + 2 * p ** 2 - p ** 3
    pi = [(1 - p) ** 4 / D, p * (1 - p) / D, p * (2 - p) * (1 - p) ** 2 / D, p ** 2 * (2 - p) / D]
    return {"D": D, "pi": pi, "perf": (2 - p) * (1 - p) * (1 - p + p * p) / D}


def reflex_stationary_numeric(p: float) -> dict:
    """Stationary distribution of reflex_relative_chain by a linear solve, and the performance it implies."""
    import numpy as np
    P = np.array(reflex_relative_chain(p))
    A = np.vstack([P.T - np.eye(4), np.ones(4)])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(4), 1.0], rcond=None)[0]
    dirty = np.array([0, 1, 1, 2])
    return {"P": P, "pi": pi, "perf": float(2 - pi @ dirty)}


# ---------------------------------------------- ai-landscape:n2  sample size for a proportion
def sample_size(p: float, h: float, z: float = 1.96) -> dict:
    n = z * z * p * (1 - p) / h ** 2
    return {"n": n, "n_ceil": math.ceil(n)}


# ---------------------------------------------- cs-foundations:n1  present-key lookup cost, exactly
def present_key_cost_exact(n: int, m: int):
    """Average number of keys compared when looking up a stored key, averaged over the target key (uniform among the
    n stored keys) and over all m**n equally likely slot assignments; keys are appended in insertion order.
    Returned as a Fraction."""
    import itertools
    from fractions import Fraction
    total = Fraction(0)
    for slots in itertools.product(range(m), repeat=n):
        for i in range(n):                                 # key i is compared after every earlier key in its slot
            total += 1 + sum(1 for j in range(i) if slots[j] == slots[i])
    return total / (n * m ** n)


# ---------------------------------------------- cs-foundations:n2  unlimited retries
def charges_limit(q: float = 0.05, r: float = 0.1, T_values=(1, 2, 5, 10, 50)) -> dict:
    s = (1 - q) * (1 - r)
    finite = {T: (1 - q) * sum((1 - s) ** t for t in range(T)) for T in T_values}
    return {"s": s, "finite": finite, "limit": (1 - q) / s, "formula": 1 / (1 - r)}


def charges_simulated(q: float, r: float, n: int = 200_000, seed: int = 0) -> float:
    """Mean number of charges per request with unlimited retries (no idempotency key)."""
    import random
    rng = random.Random(seed)
    charges = 0
    for _ in range(n):
        while True:
            if rng.random() < q:                           # request lost: nothing charged, retry
                continue
            charges += 1
            if rng.random() >= r:                          # response arrives: stop
                break
    return charges / n


# ---------------------------------------------- python-scientific:n1  rounding error of summation
def summation_errors(n: int = 2 ** 16, seed: int = 0) -> dict:
    """Relative error of float32 sequential and pairwise summation of n uniform(0, 1) numbers against math.fsum of the
    same float32 values; and the first-order bounds (n - 1) eps / 2 and ceil(log2 n) eps / 2 with eps = 2**-23."""
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.random(n).astype(np.float32)
    exact = math.fsum(float(v) for v in x)
    s = np.float32(0.0)
    for v in x:
        s = np.float32(s + v)

    def pairwise(a):
        if len(a) == 1:
            return a[0]
        h = len(a) // 2
        return np.float32(pairwise(a[:h]) + pairwise(a[h:]))

    pw = pairwise(list(x))
    eps = 2.0 ** -23
    return {"seq": abs(float(s) - exact) / exact, "pair": abs(float(pw) - exact) / exact,
            "bound_seq": (n - 1) * eps / 2, "bound_pair": math.ceil(math.log2(n)) * eps / 2, "eps": eps}



# ================================================ [A] exercises
# ---------------------------------------------- ai-landscape:a1  a better AUC, an unchanged revenue
def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley and McNeil (1982) standard error of an AUC estimated on n_pos positives and n_neg negatives."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(var)


def paired_auc_gain(auc_a: float = 0.80, auc_b: float = 0.83, n: int = 200, n_pos: int = 20, rho: float = 0.7,
                    reps: int = 4000, seed: int = 0) -> dict:
    """Two binormal scorers with true AUC auc_a and auc_b, whose noise has correlation rho, evaluated on `reps`
    independent test sets of n customers (n_pos churners). Returns the standard deviation of the observed AUC
    difference and the share of test sets in which the better model does not look better."""
    import numpy as np
    from statistics import NormalDist
    nd = NormalDist()
    d = [math.sqrt(2) * nd.inv_cdf(a) for a in (auc_a, auc_b)]       # AUC = Phi(d / sqrt 2)
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)]
    common = rng.standard_normal((reps, n))
    scores = [y * d[k] + math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.standard_normal((reps, n)) for k in (0, 1)]

    def auc(s):                                                     # Mann-Whitney U per row, no ties
        rank = s.argsort(1).argsort(1) + 1
        return (rank[:, :n_pos].sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))
    a, b = auc(scores[0]), auc(scores[1])
    diff = b - a
    return {"mean_gain": float(diff.mean()), "sd_gain": float(diff.std(ddof=1)), "not_better": float((diff <= 0).mean()),
            "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def auc_vs_campaign_a1() -> dict:
    """Profit of the chapter's campaign under each hypothesis, from landscape.campaign_profit."""
    base = L.campaign_profit()
    return {"se_083": hanley_mcneil_se(0.83, 20, 180), "se_080": hanley_mcneil_se(0.80, 20, 180),
            "same_top": base["model"], "ignored": base["random"], "break_even": base["break_even_precision"],
            "low_value": L.campaign_profit(value=100.0)}


# ---------------------------------------------- python-scientific:a1  a notebook that cannot be rerun
def rerun_gap_a1(seeds: int = 20) -> dict:
    """AUC of the P01 churn pipeline on `seeds` different 80/20 splits, with and without the retention_offer column
    (known only after a customer asks to cancel), and the notebook's cell-order effect."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from aiguide import datasets, features
    df = datasets.to_dataframe(datasets.p01_churn())
    df["days_since_login"] = df["days_since_login"].astype(float)
    y = df["churn"].to_numpy()
    out = {}
    for leak in (False, True):
        a = []
        for s in range(seeds):
            tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=s, stratify=y)
            p = features.p01_pipeline(drop_leak=not leak).fit(df.iloc[tr], y[tr])
            a.append(roc_auc_score(y[te], p.predict_proba(df.iloc[te])[:, 1]))
        a = np.array(a)
        out["leak" if leak else "clean"] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": float(a.min()),
                                            "max": float(a.max())}
    out["cells_in_order"] = SC.run_cells([1, 2, 3])
    out["cells_rerun"] = SC.run_cells([1, 3, 2])
    return out


# ---------------------------------------------- cs-foundations:a1  a leaky window in the point-in-time join
LEAKY_30 = CS.POINT_IN_TIME.replace("e.day < l.day", "e.day <= l.day + 30")


def make_churn_db(n_customers: int = 2000, days: int = 330, p_event: float = 0.3, seed: int = 0):
    """Like cs_foundations.make_db, but a churner (20% of customers) stops generating events on the label day, so the
    events after the label carry the answer. Labels fall on days 200--299."""
    import random
    import sqlite3
    rng = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, customer INTEGER, day INTEGER, amount REAL)")
    db.execute("CREATE TABLE labels (customer INTEGER, day INTEGER, churned INTEGER)")
    events = []
    for c in range(n_customers):
        label_day, churned = 200 + rng.randrange(100), int(rng.random() < 0.2)
        db.execute("INSERT INTO labels VALUES (?, ?, ?)", (c, label_day, churned))
        last = label_day if churned else days
        events += [(c, d, round(rng.uniform(1, 100), 2)) for d in range(last) if rng.random() < p_event]
    db.executemany("INSERT INTO events (customer, day, amount) VALUES (?, ?, ?)", events)
    db.execute("CREATE INDEX idx_events_customer ON events(customer)")
    return db


def rank_auc(scores, labels) -> float:
    """AUC of a score by the rank (Mann-Whitney) formula, ties counted one half."""
    import numpy as np
    from scipy.stats import rankdata
    s, y = np.asarray(scores, float), np.asarray(labels)
    r = rankdata(s)
    n1 = int((y == 1).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def sentinel_rows_changed(db, query: str, offset: int = 0) -> int:
    """Leakage test: copy the database, add one huge event at day = label day + offset for every label, run the query on
    both copies and count the labels whose feature changed. A point-in-time feature must change for none when offset >= 0."""
    before = {(c, d): s for c, d, _, s in db.execute(query)}
    db.execute("SAVEPOINT sentinel")
    try:
        db.execute("INSERT INTO events (customer, day, amount) SELECT customer, day + ?, 1000000 FROM labels", (offset,))
        after = {(c, d): s for c, d, _, s in db.execute(query)}
    finally:
        db.execute("ROLLBACK TO sentinel")
        db.execute("RELEASE sentinel")
    return sum(abs((after[k] or 0) - (before[k] or 0)) > 1e-6 for k in before)


def leaky_window_a1(seed: int = 0) -> dict:
    """The effect of `e.day <= l.day + 30`: share of rows and of spend affected on the chapter's database, the AUC of the
    feature as validated (leaky) against as served (point in time) on the churn table (the better of AUC and 1 - AUC, since
    the leaked spend is *lower* for churners), and the sentinel test."""
    db = CS.make_db(seed=seed)
    db.execute("CREATE INDEX IF NOT EXISTS idx_events_customer ON events(customer)")
    ok = {(c, d): s for c, d, _, s in db.execute(CS.POINT_IN_TIME)}
    bad = {(c, d): s for c, d, _, s in db.execute(LEAKY_30)}
    rows_with_future = sum(abs((bad[k] or 0) - (ok[k] or 0)) > 1e-9 for k in ok)
    future_share = sum((bad[k] or 0) - (ok[k] or 0) for k in ok) / sum(bad[k] or 0 for k in ok)
    cdb = make_churn_db(seed=seed)
    pit = list(cdb.execute(CS.POINT_IN_TIME))
    leaky = list(cdb.execute(LEAKY_30))
    y = [r[2] for r in pit]
    return {"rows": len(ok), "rows_with_future": rows_with_future, "future_share": future_share,
            "auc_pit": max(a := rank_auc([r[3] or 0 for r in pit], y), 1 - a),
            "auc_leaky": max(b := rank_auc([r[3] or 0 for r in leaky], y), 1 - b),
            "sentinel_pit": sentinel_rows_changed(cdb, CS.POINT_IN_TIME), "sentinel_leaky": sentinel_rows_changed(cdb, LEAKY_30),
            "sentinel_leaky_far": sentinel_rows_changed(cdb, LEAKY_30, 31), "sentinel_open": sentinel_rows_changed(cdb, CS.LEAKY),
            "churn_rate": sum(y) / len(y)}


# ---------------------------------------------- ai-landscape:a2  a vacuum agent with memory
def stateful_vacuum(wait: int):
    """Agent with memory (a closure): suck if the square is dirty; otherwise stay put until `wait` steps have passed
    since it left the other square (which it left clean), then go there. `wait = 0` moves at once, like the reflex agent."""
    state = {"since": 0}

    def agent(percept):
        location, dirty = percept
        state["since"] += 1
        if dirty:
            return "Suck"
        if state["since"] > wait:
            state["since"] = 0
            return "Right" if location == "A" else "Left"
        return "NoOp"
    return agent


def vacuum_optimum(p_dirt: float = 0.1, iters: int = 20000) -> dict:
    """Best long-run mean number of clean squares per step of an agent that sees both squares (full state
    (location, dirt A, dirt B), actions Suck / Left / Right / NoOp; same dynamics as landscape.run_agent: act, then
    each clean square gets dirty w.p. p_dirt; reward = clean squares after that). Relative value iteration."""
    import numpy as np
    states = [(loc, a, b) for loc in (0, 1) for a in (0, 1) for b in (0, 1)]
    index = {s: i for i, s in enumerate(states)}
    acts = ("Suck", "Left", "Right", "NoOp")

    def after(s, act):
        loc, a, b = s
        d = [a, b]
        if act == "Suck":
            d[loc] = 0
        elif act == "Left":
            loc = 0
        elif act == "Right":
            loc = 1
        return loc, d

    P = np.zeros((4, 8, 8))
    R = np.zeros((4, 8))
    for k, act in enumerate(acts):
        for s in states:
            loc, d = after(s, act)
            for na in ((0, 1) if d[0] == 0 else (1,)):
                for nb in ((0, 1) if d[1] == 0 else (1,)):
                    pr = (1.0 if d[0] else (p_dirt if na else 1 - p_dirt)) * (1.0 if d[1] else (p_dirt if nb else 1 - p_dirt))
                    P[k, index[s], index[(loc, na, nb)]] += pr
                    R[k, index[s]] += pr * (2 - na - nb)
    h = np.zeros(8)
    for _ in range(iters):
        q = R + P @ h
        new = q.max(0)
        gain = new[0] - h[0]
        h = new - new[0]
    policy = {states[i]: acts[int((R + P @ h)[:, i].argmax())] for i in range(8)}
    return {"gain": float(gain), "policy": policy}


def stateful_a2(waits=(0, 1, 2, 3, 4, 5, 6, 8, 10), steps: int = 200_000) -> dict:
    """Simulated performance (landscape.run_agent, seed 0) of the reflex agent and of the stateful agent for several
    waiting times, the exact reflex value, and the optimum of an agent that sees both squares."""
    out = {"reflex": L.run_agent(L.reflex_vacuum, steps=steps), "exact_reflex": L.agents_experiment(steps=1000)["reflex_exact"]}
    out["waits"] = {w: L.run_agent(stateful_vacuum(w), steps=steps) for w in waits}
    out["optimum"] = vacuum_optimum()
    return out


# ---------------------------------------------- python-scientific:a2  online mean and variance
def welford(values):
    """Welford's update: one value at a time, O(1) memory. Returns (n, mean, population variance)."""
    n, mean, m2 = 0, 0.0, 0.0
    for x in values:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return n, mean, m2 / n if n else float("nan")


def online_variance_a2(n: int = 10 ** 6, seed: int = 0) -> dict:
    """Welford against naive_variance and two_pass_variance on the small example and on n values 1e9 + N(0, 1)."""
    import numpy as np
    small = [1e9 + v for v in (4, 7, 13, 16)]
    rng = np.random.default_rng(seed)
    big = (1e9 + rng.standard_normal(n)).tolist()
    exact = float(np.var(np.array(big) - 1e9))          # shifting by 1e9 is exact in float64 for these values
    w, t, nv = welford(big)[2], SC.two_pass_variance(big), SC.naive_variance(big)
    return {"small_welford": welford(small)[2], "small_naive": SC.naive_variance(small), "small_two_pass": SC.two_pass_variance(small),
            "welford": w, "two_pass": t, "naive": nv, "reference": exact, "rel_welford": abs(w - exact) / exact,
            "rel_two_pass": abs(t - exact) / exact, "rel_naive": abs(nv - exact) / exact}


# ---------------------------------------------- cs-foundations:a2  open addressing with linear probing
class LinearProbing:
    """Open-addressing hash table with linear probing; `probes` counts the slots inspected by the last search."""

    def __init__(self, m: int):
        self.m, self.slots, self.probes = m, [None] * m, 0

    def insert(self, key):
        i = hash(key) % self.m
        while self.slots[i] is not None:
            i = (i + 1) % self.m
        self.slots[i] = key

    def search(self, key) -> bool:
        i, self.probes = hash(key) % self.m, 1
        while self.slots[i] is not None:
            if self.slots[i] == key:
                return True
            i, self.probes = (i + 1) % self.m, self.probes + 1
        return False


def probing_a2(m: int = 20011, loads=(0.1, 0.3, 0.5, 0.7, 0.8, 0.9), seed: int = 0) -> dict:
    """Mean probes for present keys and absent keys at load alpha, with the tables inserting alpha m random integer keys,
    against Knuth's formulas (1 + 1/(1 - a))/2 and (1 + 1/(1 - a)^2)/2 for a uniform hash."""
    rng = random.Random(seed)
    out = {}
    for a in loads:
        keys = rng.sample(range(10 ** 9), int(a * m))
        t = LinearProbing(m)
        for k in keys:
            t.insert(k)
        present = absent = 0
        for k in keys:
            t.search(k)
            present += t.probes
        absent_keys = rng.sample(range(10 ** 9, 2 * 10 ** 9), 2000)
        for k in absent_keys:
            t.search(k)
            absent += t.probes
        out[a] = {"present": present / len(keys), "absent": absent / len(absent_keys),
                  "present_formula": 0.5 * (1 + 1 / (1 - a)), "absent_formula": 0.5 * (1 + 1 / (1 - a) ** 2)}
    return out


# ---------------------------------------------- python-scientific:a3  exploring the P01 table
def eda_a3() -> dict:
    """dtypes, missing counts, churn rate by region and by support-call band, and the retention_offer column."""
    import numpy as np
    from aiguide import datasets
    df = datasets.to_dataframe(datasets.p01_churn())
    out = {"rows": len(df), "dtypes": {c: str(t) for c, t in df.dtypes.items()},
           "missing": {c: int(v) for c, v in df.isna().sum().items() if v}, "churn_rate": float(df["churn"].mean()),
           "by_region": {k: float(v) for k, v in df.groupby("region", observed=True)["churn"].mean().items()},
           "by_calls": {k: float(v) for k, v in df.assign(band=np.minimum(df["support_calls_90d"], 4)).groupby("band")["churn"].mean().items()}}
    out["offer_given_churn"] = float(df.loc[df["churn"] == 1, "retention_offer"].mean())
    out["offer_given_stay"] = float(df.loc[df["churn"] == 0, "retention_offer"].mean())
    out["tenure_mean"], out["spend_mean"] = float(df["tenure_months"].mean()), float(df["monthly_spend"].mean())
    return out


# ---------------------------------------------- ai-landscape:a3  a reading route to the RAG chapter
def route_a3(target: str = "rag", known=("python-scientific", "statistics-information")) -> dict:
    """Chapters on the prerequisite closure of `target` (outline order), the same list without the chapters the reader already
    knows (the other prerequisites stay: a chapter is dropped only if it is named), the longest prerequisite chain inside
    the route, and the chapters of the path `app` ('Kỹ sư ứng dụng AI') that the route does not need."""
    o = L.parse_outline()
    chs, paths = o["chapters"], L.expand_paths(o)
    need, stack = set(), [target]
    while stack:
        c = stack.pop()
        if c not in need:
            need.add(c)
            stack += [p for p in chs[c]["pre"] if p != c]
    closure = [c for c in chs if c in need]
    route = [c for c in closure if c not in known]
    app = paths["app"]
    return {"closure": closure, "route": route, "chain": L.longest_chain(o, within=route)[0], "path_size": len(app),
            "route_in_path": all(c in app for c in route), "outside": len([c for c in app if c not in route])}
