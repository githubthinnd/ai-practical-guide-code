"""Project P07: a reference solution of the milestones that put P01 into production (Appendix F).

Real infrastructure (a registry service, containers, a traffic router, a load generator, a metrics store) is replaced
by the in-process simulators of the MLOps chapters: aiguide.dataeng (contracts, point-in-time lookups, fingerprints),
aiguide.system_design (freshness, feedback holdout, queues, the stale-threshold experiment), aiguide.mlops (run ids,
gates, planted bugs, continuous training), aiguide.serving (canary, autoscaling, quotas) and aiguide.monitoring (drift,
slice monitor, burn rate). Everything that is measured here is measured on those simulators; the appendix says what
changes on real infrastructure. Money is in thousand dong. Requires numpy and scikit-learn.
"""
import hashlib
import json
import math

import numpy as np


# ---------------------------------------------- listings
def features_as_of(cust, logins, calls, t):
    """Point-in-time features of one customer at time t (days):
    only events at or before t are visible. `logins` and
    `calls` are sorted event times of this customer."""
    from aiguide.dataeng import as_of
    last = as_of(logins, logins, t)
    n_calls = sum(t - 90 < c <= t for c in calls)
    return {**cust, "support_calls_90d": min(10, n_calls),
            "days_since_login": None if last is None
            else min(90, int(round(t - last)))}


class ScoringService:
    """In-process stand-in for the scoring container: input
    validation, a flagged fallback, batch scoring, health."""

    def __init__(self, model, contract, fallback):
        self.model, self.contract = model, contract
        self.fallback, self.ready = fallback, model is not None

    def score(self, X):
        bad = ~self.contract(X)
        try:
            s, flag = self.model.predict_proba(X)[:, 1], False
        except Exception:
            s, flag = self.fallback(X), True
        return np.where(bad, np.nan, s), bad, flag

    def live(self):
        return True


# ---------------------------------------------- milestone 0: three sources and a point-in-time pipeline
LABEL_DAY, EXTRACT_DAY = 0.0, 30.0


def sources(seed: int = 0):
    """The P01 customers as three sources. Billing (batch): id, region, plan, tenure, spend. Login events (stream): the
    last login before the label day sits exactly days_since_login days before it, earlier logins are random; customers
    who stay keep logging in after the label day. Call records: support_calls_90d calls in the 90 days before the label
    day; after it, churners call to cancel (Poisson mean 3) and others rarely (mean 0.3). Labels from the generator."""
    from aiguide.datasets import p01_churn
    rng = np.random.default_rng(seed)
    rows = p01_churn()
    billing, logins, calls, y = [], {}, {}, []
    for r in rows:
        cid = r["customer_id"]
        billing.append({k: r[k] for k in ("customer_id", "region", "plan", "tenure_months", "monthly_spend")})
        ev = []
        if r["days_since_login"] is not None:
            last = LABEL_DAY - r["days_since_login"]
            ev = sorted(rng.uniform(last - 120, last, rng.poisson(4)).tolist()) + [last]
        if not r["churn"]:
            ev += sorted(rng.uniform(LABEL_DAY + 0.5, EXTRACT_DAY, rng.poisson(3)).tolist())
        logins[cid] = ev
        before = sorted(rng.uniform(LABEL_DAY - 89.99, LABEL_DAY, r["support_calls_90d"]).tolist())
        after = sorted(rng.uniform(LABEL_DAY + 0.01, EXTRACT_DAY, rng.poisson(3 if r["churn"] else 0.3)).tolist())
        calls[cid] = before + after
        y.append(r["churn"])
    return billing, logins, calls, np.array(y)


SOURCE_CONTRACTS = {
    "billing": {"columns": ["customer_id", "region", "plan", "tenure_months", "monthly_spend"],
                "range": {"monthly_spend": (1, 5000), "tenure_months": (1, 72)},
                "allowed": {"plan": {"basic", "standard", "premium"}, "region": {"north", "central", "south", "highlands"}},
                "unique": ["customer_id"]},
    "logins": {"columns": ["customer_id", "time"], "range": {"time": (-400, EXTRACT_DAY)}},
    "calls": {"columns": ["customer_id", "time"], "range": {"time": (-400, EXTRACT_DAY)}},
}


def feature_rows(billing, logins, calls, t):
    return [features_as_of(b, logins[b["customer_id"]], calls[b["customer_id"]], t) for b in billing]


def matrix(rows):
    """The six model inputs of aiguide.framing.p01_arrays from feature rows."""
    from aiguide.datasets import PLANS
    return np.array([[math.log(r["monthly_spend"]), r["tenure_months"], r["support_calls_90d"],
                      r["days_since_login"] if r["days_since_login"] is not None else 30, PLANS.index(r["plan"]),
                      float(r["region"] == "highlands")] for r in rows])


def m0_pipeline(seed: int = 0) -> dict:
    """Contracts on each source and on the five planted defects of the data-engineering chapter; point-in-time features
    against the P01 table; fingerprints of two runs and the lineage record; offline AUC against the AUC of the same
    model on features rebuilt at scoring time, for the point-in-time join and for a naive join at the extraction day."""
    from sklearn.metrics import roc_auc_score
    from aiguide.dataeng import check_contract, contract_experiment, fingerprint
    from aiguide.datasets import p01_churn
    from aiguide.framing import fit_lr, split
    from aiguide.mlops import run_id
    billing, logins, calls, y = sources(seed)
    ev = lambda d: [{"customer_id": k, "time": t} for k, v in d.items() for t in v]
    src = {"billing": check_contract(billing, SOURCE_CONTRACTS["billing"]),
           "logins": check_contract(ev(logins), SOURCE_CONTRACTS["logins"]),
           "calls": check_contract(ev(calls), SOURCE_CONTRACTS["calls"])}
    defects = contract_experiment()
    pit = feature_rows(billing, logins, calls, LABEL_DAY)
    truth = [{k: r[k] for k in pit[0]} for r in p01_churn()]
    same = sum(a == b for a, b in zip(pit, truth))
    fp1 = fingerprint([dict(r, churn=int(c)) for r, c in zip(pit, y)])
    b2, l2, c2, y2 = sources(seed)
    fp2 = fingerprint([dict(r, churn=int(c)) for r, c in zip(feature_rows(b2, l2, c2, LABEL_DAY), y2)])
    lineage = {"sources": sorted(SOURCE_CONTRACTS), "code": "aiguide.project_p07.m0_pipeline", "seed": seed,
               "input": fingerprint(billing)[:16], "output": fp1[:16]}
    naive = feature_rows(billing, logins, calls, EXTRACT_DAY)
    Xp, Xn = matrix(pit), matrix(naive)
    tr, te = split(len(y), 0)
    out = {"source_violations": src, "defects": defects, "pit_equal_p01": same, "n": len(pit),
           "fp1": fp1[:16], "fp2": fp2[:16], "run_id": run_id(lineage), "lineage": lineage}
    for name, Xtrain in (("pit", Xp), ("naive", Xn)):
        m = fit_lr(Xtrain[tr], y[tr])
        off = roc_auc_score(y[te], m.predict_proba(Xtrain[te])[:, 1])
        Xscore = matrix(feature_rows([billing[i] for i in te], logins, calls, LABEL_DAY))
        on = roc_auc_score(y[te], m.predict_proba(Xscore)[:, 1])
        out[name] = {"offline": float(off), "scoring": float(on), "gap": float(off - on)}
    return out


# ---------------------------------------------- milestone 1: the design document
SLO = {"batch_deadline_h": 8, "batch_nights": (29, 30), "online_p95_ms": 200, "online_availability": 0.995,
       "freshness_days": 1, "peak_rps": 100.0}


def m1_design(seeds: int = 50) -> dict:
    """Numbers of the design document: share of interventions in time and expected profit per campaign for daily,
    hourly and streaming prediction; holdout share against the spread of the campaign-effect estimate; replicas for the
    online lookup at the peak load (formula and simulation); the calibration contract against the cace versions."""
    from aiguide.framing import p01_arrays, split
    from aiguide.serving import MU_R, need
    from aiguide.system_design import POLICIES, cace_experiment, feedback_experiment, feedback_seeds, in_time, p95
    from aiguide.system_design import simulate_queue
    cace = cace_experiment()
    base = cace["v3"]["profit"]
    modes = {k: {"in_time": in_time(per, lag, 48.0), "profit": in_time(per, lag, 48.0) * base}
             for k, (per, lag) in POLICIES.items()}
    hold = {}
    for h in (0.05, 0.1, 0.2):
        r = feedback_seeds(seeds, h)
        hold[h] = {"sd": r["sd"], "mean": r["mean"], "coverage": r["coverage"],
                   "cost": feedback_experiment(0, h)["holdout_cost"]}
    c = need(SLO["peak_rps"])
    sim = float(np.quantile(simulate_queue(c, SLO["peak_rps"], MU_R)[10_000:], 0.95)) * 1000
    _, y, _ = p01_arrays()
    _, te = split(len(y), 0)
    rate = float(y[te].mean())
    contract = {k: {"mean": cace[k]["mean"], "gap": cace[k]["mean"] - rate, "passes": abs(cace[k]["mean"] - rate) <= 0.02}
                for k in ("v1", "v2", "v3")}
    return {"modes": modes, "base_profit": base, "holdout": hold, "replicas": c,
            "p95_formula": p95(c, SLO["peak_rps"], MU_R) * 1000, "p95_sim": sim,
            "p95_minus_one": p95(c - 1, SLO["peak_rps"], MU_R) * 1000, "observed_rate": rate, "contract": contract}


# ---------------------------------------------- milestone 2: tracking, registry and continuous training
def m2_tracking(k: int = 20, seed: int = 0) -> dict:
    """A run record and its id, rebuilt from the record to the same id and score; k candidate configurations chosen on
    a validation split carved from the training customers, the winner's AUC on the untouched test customers; the five
    planted bugs against the five tests and the promotion gate."""
    from sklearn.metrics import roc_auc_score
    from aiguide.dataeng import fingerprint
    from aiguide.framing import p01_arrays, split
    from aiguide.mlops import _lr, bug_experiment, candidate_configs, promote, run_id
    X, y, _ = p01_arrays()
    tr, te = split(len(y), seed)
    fit_tr, va = tr[:2500], tr[2500:]
    data_fp = fingerprint([{"i": int(i)} for i in tr])[:16]

    def train(rec):
        m = _lr(rec["params"]["C"]).fit(X[fit_tr][:, rec["params"]["cols"]], y[fit_tr])
        return roc_auc_score(y[va], m.predict_proba(X[va][:, rec["params"]["cols"]])[:, 1]), m
    trials = []
    for cfg in candidate_configs(k, seed):
        rec = {"data": data_fp, "code": "project_p07@m2", "params": cfg, "seed": seed, "env": "code/pyproject.toml"}
        auc, m = train(rec)
        trials.append((auc, run_id(rec), rec, m))
    best = max(trials, key=lambda t: t[0])
    auc_again, _ = train(json.loads(json.dumps(best[2])))
    test_auc = roc_auc_score(y[te], best[3].predict_proba(X[te][:, best[2]["params"]["cols"]])[:, 1])
    bugs = bug_experiment()

    def gate(test):
        return lambda cand, champ: (bugs[cand]["tests"][test], test)
    gates = [gate(t) for t in ("auc", "calib", "slice", "directional", "consistency")]
    promoted = {v: promote(v, "ref", gates) for v in ("ref", "calib", "clip", "region", "swap", "fill")}
    return {"configs": k, "best_id": best[1], "best_id_again": run_id(json.loads(json.dumps(best[2]))),
            "val_auc": float(best[0]), "val_auc_again": float(auc_again), "test_auc": float(test_auc),
            "params": best[2]["params"], "promoted": {v: (ok, failed) for v, (ok, failed) in promoted.items()},
            "tests": {v: bugs[v]["tests"] for v in promoted}}


class CachedDag:
    """A tiny orchestrator: a step's result is cached under the hash of its name, its parameters and the keys of its
    inputs; a failing step is retried up to `retries` times. `executed` lists the steps actually run."""

    def __init__(self, retries: int = 2):
        self.cache, self.executed, self.retries = {}, [], retries

    def run(self, name, fn, params, inputs):
        key = hashlib.sha256(json.dumps([name, params, [k for k, _ in inputs]], sort_keys=True).encode()).hexdigest()
        if key not in self.cache:
            for attempt in range(self.retries + 1):
                try:
                    self.cache[key] = fn(params, *[v for _, v in inputs])
                    break
                except RuntimeError:
                    if attempt == self.retries:
                        raise
            self.executed.append(name)
        return key, self.cache[key]


def m2_dag(seed: int = 0) -> dict:
    """The monthly training pipeline (extract, validate, features, train, evaluate) on the cached DAG: steps run the
    first time, after changing only the regularization C, and with a transient failure of `extract`; a month whose data
    gate fails stops before training."""
    from sklearn.metrics import roc_auc_score
    from aiguide.framing import fit_lr, p01_arrays, split
    from aiguide.mlops import _lr
    fails = {"n": 0}

    def extract(p):
        if p.get("flaky") and fails["n"] < 1:
            fails["n"] += 1
            raise RuntimeError("timeout")
        return p01_arrays()

    def validate(p, d):
        X, y, _ = d
        if abs(y.mean() - p["expected_rate"]) > p["gate"]:
            raise ValueError("data gate: churn rate moved")
        return d

    def features(p, d):
        X, y, _ = d
        tr, te = split(len(y), seed)
        return X[tr], y[tr], X[te], y[te]

    def train(p, f):
        return _lr(p["C"]).fit(f[0], f[1])

    def evaluate(p, f, m):
        return float(roc_auc_score(f[3], m.predict_proba(f[2])[:, 1]))

    def pipeline(dag, C, flaky=False, rate=0.18):
        e = dag.run("extract", extract, {"month": 1, "flaky": flaky}, [])
        v = dag.run("validate", validate, {"expected_rate": rate, "gate": 0.05}, [e])
        f = dag.run("features", features, {"version": 1}, [v])
        m = dag.run("train", train, {"C": C}, [f])
        a = dag.run("evaluate", evaluate, {}, [f, m])
        return a[1]
    dag = CachedDag()
    auc1 = pipeline(dag, 1.0)
    first = list(dag.executed)
    dag.executed.clear()
    auc2 = pipeline(dag, 0.1)
    second = list(dag.executed)
    flaky = CachedDag()
    pipeline(flaky, 1.0, flaky=True)
    gated = CachedDag()
    try:
        pipeline(gated, 1.0, rate=0.30)
        stopped = None
    except ValueError as err:
        stopped = str(err)
    return {"first": first, "second": second, "auc1": auc1, "auc2": auc2, "flaky_runs": flaky.executed,
            "flaky_failures": fails["n"], "gated_executed": gated.executed, "gate_message": stopped}


# ---------------------------------------------- milestone 3: prediction service, canary and load test
def m3_service(seed: int = 0) -> dict:
    """The scoring service on the 1500 test customers: agreement with the offline scores, rejected invalid rows, the
    flagged fallback when the model fails; the shadow comparison that catches the silent fill bug; the loud-bug
    exposure of canaries of 1% and 5%; open-loop load test of the online lookup at the peak and the largest load that
    meets the p95 objective."""
    from aiguide.datasets import p01_churn
    from aiguide.framing import fit_lr, p01_arrays, split
    from aiguide.mlops import _serving
    from aiguide.serving import ALERT, MU_R, RATE, need, per_arm
    from aiguide.system_design import p95, simulate_queue
    X, y, _ = p01_arrays()
    tr, te = split(len(y), seed)
    model = fit_lr(X[tr], y[tr])
    offline = model.predict_proba(X[te])[:, 1]
    lo, hi = np.array([0, 1, 0, 0, 0, 0]), np.array([math.log(5000), 72, 10, 90, 2, 1])
    contract = lambda A: np.all((A >= lo) & (A <= hi), axis=1)
    svc = ScoringService(model, contract, fallback=lambda A: (A[:, 2] >= 3).astype(float))
    s, bad, flag = svc.score(X[te])
    Xbad = X[te][:20].copy()
    Xbad[:10, 1] *= 30                                           # tenure in days
    _, bad2, _ = svc.score(Xbad)

    class Broken:
        def predict_proba(self, A):
            raise RuntimeError("model file missing")
    fb, _, flag_fb = ScoringService(Broken(), contract, svc.fallback).score(X[te])
    missing = np.array([r["days_since_login"] is None for r in p01_churn()])[te]
    shadow = model.predict_proba(_serving(X[te], missing, "fill"))[:, 1]
    differ = np.abs(shadow - offline) > 1e-9
    n = per_arm(0.01, 0.02)
    canary = {}
    for f in (0.01, 0.05):
        window = n / (f * RATE)                                  # seconds to the canary decision
        canary[f] = {"minutes": window / 60, "loud_failed": f * RATE * ALERT,
                     "loud_share": f * RATE * ALERT / (RATE * window)}
    c = need(100.0)
    load = {}
    for lam in (100.0, 110.0, 120.0, 130.0):
        load[lam] = {"formula": p95(c, lam, MU_R) * 1000,
                     "sim": float(np.quantile(simulate_queue(c, lam, MU_R, seed=seed)[10_000:], 0.95)) * 1000}
    return {"max_diff": float(np.nanmax(np.abs(s - offline))), "rejected_clean": int(bad.sum()),
            "rejected_planted": int(bad2.sum()), "fallback_flag": bool(flag_fb), "ok_flag": bool(flag),
            "fallback_contacted": int(np.sum(fb > 0.5)), "shadow_differ": int(differ.sum()),
            "first_differ": int(np.argmax(differ)) + 1, "missing": int(missing.sum()), "per_arm": n,
            "canary": canary, "replicas": c, "load": load, "live": svc.live(), "ready": svc.ready}


# ---------------------------------------------- milestone 4: monitoring, drift and runbook
def m4_monitoring(seed: int = 0) -> dict:
    """Time to detection of three replayed incidents: a harmless covariate drift (PSI of days since login above 0.2), a
    concept drift (monthly calibration z beyond 3 once the month's labels arrive two months later, against the first
    month whose regret exceeds 2%), and the fill-value bug (a day without any missing login); the latency burn-rate
    alarm."""
    from aiguide.monitoring import burn_rate, drift_scenarios, null_rate_alarm
    from aiguide.serving import error_budget
    months = tuple(range(13))
    d = drift_scenarios(months=months, seed=seed)
    cov, con = d["covariate"], d["concept"]
    psi_alarm = next((t for t in months if cov[t]["psi_login"] > 0.2), None)
    regret_2 = next((t for t in months if con[t]["regret"] > 0.02), None)
    z_alarm = next((t for t in months if abs(con[t]["z"]) > 3), None)
    return {"covariate": {"psi_alarm_month": psi_alarm, "max_regret": max(cov[t]["regret"] for t in months),
                          "psi_score_12": cov[12]["psi_score"]},
            "concept": {"regret_2_month": regret_2, "regret_at": con[regret_2]["regret"] if regret_2 is not None else None,
                        "z_alarm_month": z_alarm, "known_at": con[z_alarm]["known_at"] if z_alarm is not None else None,
                        "psi_score_12": con[12]["psi_score"], "z": {t: con[t]["z"] for t in months},
                        "regret": {t: con[t]["regret"] for t in months}},
            "fill_bug": null_rate_alarm(), "budget": error_budget(0.995),
            "burn_example": burn_rate(144, 2000, 0.995)}
