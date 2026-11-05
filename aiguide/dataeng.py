"""Data engineering for AI (chapter: Data Engineering for AI).

Every experiment plants the property it measures: a table whose byte layout is known, an event stream with known
event times, delays and duplicate deliveries, defects injected into the P01 table, annotators with known accuracies,
snapshots with a known share of changed rows, support-call events placed before and after the label date, and
synthetic data generated in a known way. Pure Python plus numpy and scikit-learn; zlib and hashlib from the standard
library.
"""
import bisect
import hashlib
import json
import math
import zlib

import numpy as np


# ---------------------------------------------- listings
def check_contract(rows, contract):
    """Check a batch of dict rows against a data contract;
    return the list of violated clauses."""
    bad = []
    cols = set(contract["columns"])
    if any(set(r) != cols for r in rows):
        bad.append("schema")
    for c, (lo, hi) in contract.get("range", {}).items():
        v = [r.get(c) for r in rows if r.get(c) is not None]
        if v and (min(v) < lo or max(v) > hi):
            bad.append(f"range:{c}")
    for c, rate in contract.get("max_null", {}).items():
        if sum(r.get(c) is None for r in rows) > rate * len(rows):
            bad.append(f"nulls:{c}")
    for c, allowed in contract.get("allowed", {}).items():
        if any(r.get(c) not in allowed for r in rows):
            bad.append(f"values:{c}")
    for c in contract.get("unique", []):
        if len({r.get(c) for r in rows}) < len(rows):
            bad.append(f"unique:{c}")
    return bad


def window_counts(events, size, delay):
    """Tumbling event-time windows with a watermark that trails
    the largest event time seen by `delay`. Events (event_time,
    arrival_time), in arrival order. A window is emitted once the
    watermark passes its end; later events for it are dropped."""
    counts, emitted, dropped = {}, {}, 0
    top = -math.inf
    for t_event, t_arrival in events:
        w = int(t_event // size)
        if (w + 1) * size <= top - delay:    # window already closed
            dropped += 1
            continue
        counts[w] = counts.get(w, 0) + 1
        top = max(top, t_event)
        for k in sorted(counts):
            if (k + 1) * size <= top - delay:   # watermark passed
                emitted[k] = (counts.pop(k), t_arrival)
    return emitted, dropped


def dawid_skene(L, iters=50):
    """EM for binary labels L (items x annotators, values 0/1):
    estimate each annotator's sensitivity and specificity and the
    posterior probability that each item is positive."""
    q = L.mean(axis=1)                      # start: share of 1 votes
    for _ in range(iters):
        prior = q.mean()
        sens = (q[:, None] * L).sum(0) / q.sum()
        spec = ((1 - q)[:, None] * (1 - L)).sum(0) / (1 - q).sum()
        lp = np.log(prior) + (L * np.log(sens)
                              + (1 - L) * np.log(1 - sens)).sum(1)
        ln = np.log(1 - prior) + ((1 - L) * np.log(spec)
                                  + L * np.log(1 - spec)).sum(1)
        q = 1 / (1 + np.exp(ln - lp))
    return q, sens, spec


def as_of(times, values, t):
    """Point-in-time lookup: the last value recorded at or before
    t (None if nothing was known yet); times must be sorted."""
    i = bisect.bisect_right(times, t)
    return values[i - 1] if i else None


def fingerprint(rows):
    """Order-independent fingerprint of a dataset: hash each row
    in canonical form, sort the hashes, hash the list."""
    h = sorted(hashlib.sha256(json.dumps(r, sort_keys=True)
                              .encode()).hexdigest() for r in rows)
    return hashlib.sha256("".join(h).encode()).hexdigest()


# ---------------------------------------------- 1. storage layout
def storage_experiment(n: int = 200_000, seed: int = 0) -> dict:
    """A 20-column table (8-byte values): 12 continuous measurements, 6 low-cardinality codes, a day index (sorted, 0-364)
    and a spend column. Bytes that must be read for SUM(spend) WHERE month = 3 under a row layout, a column layout and a
    column layout partitioned by month; and zlib-compressed sizes of a continuous, a code and the day column."""
    rng = np.random.default_rng(seed)
    cont = rng.standard_normal((n, 12))
    codes = rng.integers(0, 4, (n, 6)).astype(np.float64)
    day = np.sort(rng.integers(0, 365, n)).astype(np.float64)
    spend = rng.lognormal(5, 0.5, n)
    month = np.minimum((day // 30.42).astype(int), 11)
    in_march = month == 2
    cols = {"cont": cont[:, 0], "code": codes[:, 0], "day": day, "spend": spend}
    raw = {k: v.astype(np.float64).tobytes() for k, v in cols.items()}
    comp = {k: len(zlib.compress(b, 6)) for k, b in raw.items()}
    return {"n": n, "row": n * 20 * 8, "column": n * 2 * 8, "partition": int(in_march.sum()) * 1 * 8,
            "march_rows": int(in_march.sum()), "raw_col": n * 8, "compressed": comp,
            "ratio": {k: len(raw[k]) / comp[k] for k in comp}}


# ---------------------------------------------- 2. batch and streaming
def make_stream(minutes: int = 60, rate: float = 100.0, straggler: float = 0.05, dup: float = 0.02, seed: int = 0):
    """Events with uniform event times over `minutes`; arrival = event time + delay, delay exponential (mean 10 s), and
    for a `straggler` share uniform 60-300 s. A `dup` share is delivered twice (at-least-once retry). Returns the
    deliveries in arrival order as (event_id, event_time, arrival_time) and the true count per minute."""
    rng = np.random.default_rng(seed)
    n = int(minutes * rate)
    t = np.sort(rng.uniform(0, minutes * 60, n))
    d = rng.exponential(10, n)
    late = rng.random(n) < straggler
    d[late] = rng.uniform(60, 300, late.sum())
    arr = t + d
    ids = np.arange(n)
    rep = rng.random(n) < dup
    ids = np.r_[ids, ids[rep]]
    t2, arr2 = np.r_[t, t[rep]], np.r_[arr, arr[rep] + rng.uniform(1, 30, rep.sum())]
    order = np.argsort(arr2, kind="stable")
    events = [(int(ids[i]), float(t2[i]), float(arr2[i])) for i in order]
    truth = np.bincount((t // 60).astype(int), minlength=minutes)
    return events, truth


def streaming_experiment(delays=(0, 10, 30, 120, 300), seed: int = 0) -> dict:
    """1-minute tumbling windows over the deduplicated stream: share of events dropped as late, share of windows whose
    count is exact, and mean latency (arrival time of the event that closes a window minus the window end) per
    watermark delay. Plus the over-count of a naive sum that ignores duplicate deliveries."""
    events, truth = make_stream(seed=seed)
    seen, clean = set(), []
    for i, te, ta in events:
        if i not in seen:
            seen.add(i)
            clean.append((te, ta))
    out = {"n_events": int(truth.sum()), "deliveries": len(events), "dup_share": len(events) / truth.sum() - 1}
    rows = []
    for w in delays:
        emitted, dropped = window_counts(clean, 60, w)
        exact = np.mean([emitted.get(k, (0, 0))[0] == truth[k] for k in range(len(truth) - 6)])
        lat = np.mean([emitted[k][1] - (k + 1) * 60 for k in emitted if k < len(truth) - 6])
        rows.append((w, dropped / truth.sum(), float(exact), float(lat)))
    out["rows"] = rows
    return out


# ---------------------------------------------- 3. data quality and data contracts
P01_CONTRACT = {
    "columns": ["customer_id", "region", "plan", "tenure_months", "monthly_spend", "support_calls_90d",
                "days_since_login", "retention_offer", "churn"],
    "range": {"monthly_spend": (1, 5000), "tenure_months": (1, 72), "support_calls_90d": (0, 10)},
    "max_null": {"days_since_login": 0.10},
    "allowed": {"plan": {"basic", "standard", "premium"}, "region": {"north", "central", "south", "highlands"}},
    "unique": ["customer_id"],
}


def defect_batches(seed: int = 0) -> dict:
    """Five batches of 1000 P01 customers, each with one planted defect, plus a clean batch."""
    import copy
    from aiguide.datasets import p01_churn
    rows = p01_churn()
    rng = np.random.default_rng(seed)
    base = rows[:1000]
    out = {"clean": copy.deepcopy(base)}
    b = copy.deepcopy(base)
    for r in b:
        r["tenure_months"] = r["tenure_months"] * 30                  # recorded in days instead of months
    out["unit_change"] = b
    b = copy.deepcopy(base)
    for i in rng.choice(1000, 350, replace=False):
        b[i]["days_since_login"] = None
    out["null_spike"] = b
    b = copy.deepcopy(base)
    b[970:] = copy.deepcopy(b[:30])                                   # 30 rows sent twice
    out["duplicates"] = b
    b = copy.deepcopy(base)
    for i in rng.choice(1000, 40, replace=False):
        b[i]["plan"] = "enterprise"
    out["new_category"] = b
    b = copy.deepcopy(base)
    for r in b:
        r["calls_90d"] = r.pop("support_calls_90d")
    out["renamed_column"] = b
    return out


def contract_experiment() -> dict:
    return {k: check_contract(v, P01_CONTRACT) for k, v in defect_batches().items()}


def unit_change_impact(seed: int = 0) -> dict:
    """A logistic-regression churn model (log spend, tenure, calls, plan) trained on clean P01 customers 1000-4999,
    scored on customers 0-999 as recorded and with tenure in days instead of months: AUC, mean predicted churn
    probability and share flagged at threshold 0.3, against the observed churn rate."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from aiguide.datasets import PLANS, p01_churn
    rows = p01_churn()

    def X(rs, factor=1.0):
        return np.array([[math.log(r["monthly_spend"]), r["tenure_months"] * factor, r["support_calls_90d"],
                          PLANS.index(r["plan"])] for r in rs])
    y = np.array([r["churn"] for r in rows])
    m = LogisticRegression(max_iter=1000).fit(X(rows[1000:]), y[1000:])
    out = {"churn_rate": float(y[:1000].mean()), "coef_tenure": float(m.coef_[0][1])}
    for name, f in (("clean", 1.0), ("unit_change", 30.0)):
        p = m.predict_proba(X(rows[:1000], f))[:, 1]
        out[name] = {"auc": float(roc_auc_score(y[:1000], p)), "mean_p": float(p.mean()), "flagged": float((p > 0.3).mean())}
    return out


# ---------------------------------------------- 4. labelling and label quality
def labeling_experiment(acc=(0.95, 0.80, 0.60), n: int = 2000, pos: float = 0.3, seed: int = 0) -> dict:
    """Three annotators with known accuracy label n binary items: accuracy of each annotator, of the majority vote
    (with the closed form), and of Dawid-Skene; the annotator accuracies estimated by Dawid-Skene without any truth."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos).astype(int)
    L = np.column_stack([np.where(rng.random(n) < a, y, 1 - y) for a in acc])
    maj = (L.sum(1) >= 2).astype(int)
    q, sens, spec = dawid_skene(L)
    est = sens * q.mean() + spec * (1 - q.mean())
    p1, p2, p3 = acc
    return {"annotators": [float((L[:, j] == y).mean()) for j in range(3)], "majority": float((maj == y).mean()),
            "majority_formula": p1 * p2 + p1 * p3 + p2 * p3 - 2 * p1 * p2 * p3,
            "dawid_skene": float(((q > 0.5).astype(int) == y).mean()), "estimated_acc": est.tolist()}


# ---------------------------------------------- 5. versioning and lineage
def fingerprint_example():
    """Worked example: the same three rows in two orders give one fingerprint; changing one value changes it."""
    a = [{"id": 1, "x": 2.5}, {"id": 2, "x": 1.0}, {"id": 3, "x": 4.0}]
    b = [a[2], a[0], a[1]]
    c = [{"id": 1, "x": 2.5}, {"id": 2, "x": 1.5}, {"id": 3, "x": 4.0}]
    return fingerprint(a), fingerprint(b), fingerprint(c)


def snapshot_experiment(n_rows: int = 100_000, days: int = 30, change: float = 0.001, chunks=(10, 100, 1000),
                        seed: int = 0) -> dict:
    """A table of n_rows changes `change` of its rows (at random positions) every day. Storage, in rows, of `days`
    daily snapshots as full copies versus content-addressed chunks (each distinct chunk stored once), by chunk size;
    and the probability that a chunk changes on a given day, 1 - (1 - change)^chunk."""
    out = {"full": n_rows * days, "rows": []}
    for chunk in chunks:
        rng = np.random.default_rng(seed)
        table = rng.integers(0, 2 ** 31, n_rows)
        store, stored = set(), 0
        for _ in range(days):
            for s in range(0, n_rows, chunk):
                h = hashlib.sha256(table[s:s + chunk].tobytes()).digest()
                if h not in store:
                    store.add(h)
                    stored += chunk
            idx = rng.choice(n_rows, int(change * n_rows), replace=False)
            table[idx] = rng.integers(0, 2 ** 31, len(idx))
        out["rows"].append((chunk, stored, 1 - (1 - change) ** chunk))
    return out


def overlap_experiment(seed: int = 0) -> dict:
    """P01 split 70/30 at random after 150 customers were exported twice (a duplicated extract with new ids): test rows
    whose content (customer_id excluded) also appears in training, found by row hashes, against the planted pairs that
    the split put on both sides."""
    from aiguide.datasets import p01_churn
    rows = p01_churn()
    rng = np.random.default_rng(seed)
    src = rng.choice(len(rows), 150, replace=False)
    dup = [dict(rows[i], customer_id=f"X{k:05d}") for k, i in enumerate(src)]
    data = rows + dup
    idx = rng.permutation(len(data))
    cut = int(0.7 * len(data))
    test = np.zeros(len(data), bool)
    test[idx[cut:]] = True
    key = lambda r: hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "customer_id"},
                                              sort_keys=True).encode()).hexdigest()
    train_keys = {key(data[i]) for i in idx[:cut]}
    found = sum(key(data[i]) in train_keys for i in idx[cut:])
    split_pairs = int(sum(test[i] != test[len(rows) + k] for k, i in enumerate(src)))
    return {"found": int(found), "split_pairs": split_pairs, "test_size": int(test.sum()), "expected": 150 * 2 * 0.7 * 0.3}


# ---------------------------------------------- 6. feature store: point-in-time correctness
def call_events(n: int = 4000, seed: int = 0):
    """Customers with support-call timestamps over 360 days; label date 300 for everyone; churners (known) make
    extra calls in the 30 days AFTER the label date (asking to cancel). Churn depends on the calls before it."""
    rng = np.random.default_rng(seed)
    risk = rng.gamma(2.0, 0.5, n)
    calls, churn = [], []
    for i in range(n):
        before = np.sort(rng.uniform(0, 300, rng.poisson(3 * risk[i])))
        recent = int(((before > 270) & (before <= 300)).sum())
        p = 1 / (1 + math.exp(-(-2.5 + 0.9 * recent)))
        c = int(rng.random() < p)
        after = np.sort(rng.uniform(300, 330, rng.poisson(3 if c else 0.3)))
        calls.append(np.r_[before, after].tolist())
        churn.append(c)
    return calls, np.array(churn)


def point_in_time_experiment(seed: int = 0) -> dict:
    """Feature 'calls in the last 30 days' computed as of the label date (point-in-time join) or as of the extraction
    date 330 (naive join that reads the latest value). AUC of each feature as a score; a logistic model trained on the
    naive feature and evaluated on the point-in-time feature (what it sees in production)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    calls, y = call_events(seed=seed)

    def count(ts, t):
        cum = list(range(1, len(ts) + 1))
        return (as_of(ts, cum, t) or 0) - (as_of(ts, cum, t - 30) or 0)
    pit = np.array([count(c, 300) for c in calls], float)
    naive = np.array([count(c, 330) for c in calls], float)
    half = len(y) // 2
    m = LogisticRegression().fit(naive[:half, None], y[:half])
    m2 = LogisticRegression().fit(pit[:half, None], y[:half])
    return {"churn_rate": float(y.mean()), "auc_pit": float(roc_auc_score(y, pit)), "auc_naive": float(roc_auc_score(y, naive)),
            "offline_naive": float(roc_auc_score(y[half:], m.predict_proba(naive[half:, None])[:, 1])),
            "online_naive_model": float(roc_auc_score(y[half:], m.predict_proba(pit[half:, None])[:, 1])),
            "online_naive_mean_p": float(m.predict_proba(pit[half:, None])[:, 1].mean()),
            "online_pit_model": float(roc_auc_score(y[half:], m2.predict_proba(pit[half:, None])[:, 1])),
            "online_pit_mean_p": float(m2.predict_proba(pit[half:, None])[:, 1].mean())}


# ---------------------------------------------- 7. synthetic data
def synthetic_experiment(seed: int = 0) -> dict:
    """P01 numeric features (log spend, tenure, calls, login filled with 30, plan) split into real-train (2500) and
    real-test (2500). Three training sets for a logistic-regression churn model scored on real-test: the real training
    rows (TRTR); synthetic rows from a per-class multivariate Gaussian fitted to them (TSTR); and a 'generator' that
    copies real rows with tiny noise. Privacy proxy: median distance from each synthetic row to its closest real
    training row (standardized units), against the median distance from real-test rows to real-train rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from aiguide.datasets import PLANS, p01_churn
    rows = p01_churn()
    X = np.array([[math.log(r["monthly_spend"]), r["tenure_months"], r["support_calls_90d"],
                   r["days_since_login"] if r["days_since_login"] is not None else 30, PLANS.index(r["plan"])]
                  for r in rows])
    y = np.array([r["churn"] for r in rows])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, te = idx[:2500], idx[2500:]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    syn_X, syn_y = [], []
    for c in (0, 1):
        Xc = X[tr][y[tr] == c]
        k = len(Xc)
        syn_X.append(rng.multivariate_normal(Xc.mean(0), np.cov(Xc.T), k))
        syn_y.append(np.full(k, c))
    gauss = (np.vstack(syn_X), np.concatenate(syn_y))
    copy = (X[tr] + 0.01 * sd * rng.standard_normal(X[tr].shape), y[tr])
    nn = NearestNeighbors(n_neighbors=1).fit((X[tr] - mu) / sd)
    dcr = lambda Z: float(np.median(nn.kneighbors((Z - mu) / sd)[0]))
    out = {"holdout_dcr": dcr(X[te])}
    for name, (Xs, ys) in (("real", (X[tr], y[tr])), ("gaussian", gauss), ("copy", copy)):
        m = LogisticRegression(max_iter=2000).fit((Xs - mu) / sd, ys)
        out[name] = {"auc": float(roc_auc_score(y[te], m.predict_proba((X[te] - mu) / sd)[:, 1])),
                     "dcr": dcr(Xs) if name != "real" else 0.0}
    return out


# ---------------------------------------------- figure coordinates
def watermark_curve() -> list:
    """Figure: (mean latency in s, 1 decimal; share of events dropped in %, 2 decimals) per watermark delay."""
    return [(round(lat, 1), round(float(100 * drop), 2)) for _, drop, _, lat in streaming_experiment()["rows"]]
