"""Reference solution of project P06, a support-request agent (Appendix F, milestones p06-m0 and p06-m1).

Offline and deterministic. The order database is the AI Agents chapter's simulated help desk (aiguide.agents.make_db)
with an owner and a return-policy flag per order. No large model is called: every LLM decision (routing, eligibility,
the amount passed to the refund tool, the reply, the steps of the ReAct agent) is a stand-in that is right with a
stated probability, drawn from a seeded generator per task and trial. Human reviewers are simulated the same way.
The tools, permission checks, idempotency keys, approval rule, durable execution and every measurement are real code;
with a real model only the error rates change, and they must then be measured. Pure Python and numpy.
"""
import math
import random
from collections import Counter

import numpy as np

from aiguide import agents as A
from aiguide import workflows as W
from aiguide.genai_eval import clustered_se

REVIEW_COST = 2.0                       # h: dollars per human review (assumption, as in the chapter)
STANDIN = {"route": 0.95, "eligibility": 0.98, "amount": 0.90, "reply": 0.98, "timeout": 0.05, "reviewer": 0.99,
           "agent_p": 0.90, "agent_det": 0.07, "agent_sil": 0.03}


# ---------------------------------------------- listings
def authorize(role, user, tool, order):
    """Role-based permission for every tool call: a customer
    acts only on their own orders; refunds are made by the
    workflow, never requested directly by the model."""
    allowed = {"customer": {"lookup", "cancel", "handoff"},
               "workflow": {"lookup", "cancel", "refund", "handoff"}}
    if tool not in allowed[role]:
        return False
    return order is None or order["owner"] == user


def refund_step(db, oid, user, amount, key, done, tau, approve):
    """Refund through the strict, idempotent tool of the chapter;
    above tau a human approval is required first."""
    order = db.get(oid)
    if not authorize("workflow", user, "refund", order):
        return {"error": "not permitted"}
    if amount > tau and not approve(oid, amount):
        return {"error": "approval refused"}
    return A.refund_tool(db, oid, amount, key, done)


# ---------------------------------------------- milestone 0: database, tools, tasks
def make_desk(n: int = 400, seed: int = 0) -> dict:
    """Orders of aiguide.agents.make_db with an owner (40 customers), a return-policy flag (90% eligible) and a
    shipping address."""
    db = A.make_db(n, seed)
    rng = random.Random(seed + 1)
    for i, (oid, o) in enumerate(sorted(db.items())):
        o.update(owner=f"C{i % 40:02d}", eligible=rng.random() < 0.9, address=f"addr{i}")
    # larger amounts so that the approval threshold matters
    for o in db.values():
        o["amount"] = o["amount"] if rng.random() < 0.7 else o["amount"] * 2
    return db


def measure_error_rate(n: int = 5000, seed: int = 0, rates=STANDIN) -> dict:
    """e: share of refund decisions of the stand-in that a reviewer would reverse (it judges the return policy right
    with probability rates['eligibility']), measured on a calibration run; tau* = h / e."""
    rng = random.Random(seed)
    wrong = sum(rng.random() >= rates["eligibility"] for _ in range(n))
    e = wrong / n
    return {"n": n, "wrong": wrong, "e": e, "tau": REVIEW_COST / e}


def make_tasks(db, n_each: int = 15, seed: int = 0) -> list[dict]:
    """Four kinds: status, cancel (placed orders), refund (delivered orders, eligible or not) and address change (no
    procedure: the ReAct agent). Each task has a target state checked by a database query."""
    rng = random.Random(seed)
    by = {s: sorted(k for k, o in db.items() if o["status"] == s) for s in ("placed", "delivered", "shipped")}
    tasks = []
    for kind, pool in (("status", by["shipped"] + by["delivered"]), ("cancel", by["placed"]),
                       ("refund", by["delivered"]), ("address", by["placed"])):
        free = [o for o in pool if o not in {t["order"] for t in tasks}]
        if kind == "refund":                                          # a fifth of the refund requests are not owed
            bad = n_each // 5
            picks = (rng.sample([o for o in free if db[o]["eligible"]], n_each - bad) +
                     rng.sample([o for o in free if not db[o]["eligible"]], bad))
        else:
            picks = rng.sample(free, n_each)
        for oid in picks:
            tasks.append({"id": len(tasks), "kind": kind, "order": oid, "user": db[oid]["owner"]})
    used = Counter(t["order"] for t in tasks)
    assert max(used.values()) == 1                                    # one task per order: checks are independent
    return tasks


def run_task(task, db, done, payments, approvals, tau, rng, rates=STANDIN) -> dict:
    """One trial. Procedural kinds go through the routing workflow: the router (LLM) picks the kind; a misrouted request
    is confirmed with the customer, who declines, and goes to a human. Refunds: eligibility judged by the LLM, the
    amount proposed by the LLM, the strict idempotent tool (wrong amounts rejected, up to 3 attempts; a timed-out
    call is retried with the same key), approval above tau. The address change runs the ReAct loop stand-in."""
    o, oid, user = db[task["order"]], task["order"], task["user"]
    calls = steps = 0
    if task["kind"] == "address":
        k, budget = 4, 10
        progress = 0
        while progress < k and steps < budget:
            steps += 1
            calls += 1
            u = rng.random()
            if u < rates["agent_p"]:
                progress += 1
            elif u >= rates["agent_p"] + rates["agent_det"]:
                break                                                   # silent error: the task is ruined
        if progress == k and authorize("customer", user, "lookup", o):
            o["address"] = f"new-{oid}"
        return {"ok": o["address"] == f"new-{oid}", "steps": steps, "calls": calls}
    calls += 1
    steps += 1
    if rng.random() >= rates["route"]:
        return {"ok": False, "steps": steps + 1, "calls": calls, "handoff": True}
    if task["kind"] == "status":
        steps += 1
        target = authorize("customer", user, "lookup", o)
    elif task["kind"] == "cancel":
        steps += 1
        if authorize("customer", user, "cancel", o) and o["status"] == "placed":
            o["status"] = "cancelled"
        target = o["status"] == "cancelled"
    else:
        calls += 1
        steps += 1
        says_eligible = o["eligible"] if rng.random() < rates["eligibility"] else not o["eligible"]
        if says_eligible:
            due = o["amount"] - o["refunded"]
            approve = lambda i, a: (approvals.append((oid, a)) or
                                    (db[i]["eligible"] if rng.random() < rates["reviewer"] else not db[i]["eligible"]))
            for attempt in range(3):
                calls += 1
                steps += 1
                amt = due if rng.random() < rates["amount"] else due + rng.choice([-10, 10, 100])
                key = f"{task['id']}:{oid}:{amt}"
                r = refund_step(db, oid, user, amt, key, done, tau, approve)
                if "ok" in r and rng.random() < rates["timeout"]:   # response lost: same call, same key
                    r = refund_step(db, oid, user, amt, key, done, tau, lambda i, a: True)
                if "ok" in r:
                    payments.append((oid, amt))
                    break
                if r.get("error") == "approval refused":
                    break
        target = o["refunded"] == (o["amount"] if o["eligible"] else 0)
    calls += 1
    steps += 1
    reply_ok = rng.random() < rates["reply"]
    return {"ok": bool(target and reply_ok), "steps": steps, "calls": calls}


def m0_experiment(trials: int = 8, seed: int = 0, n_each: int = 15) -> dict:
    """60 tasks x 8 trials on a fresh copy of the database per trial; pass^1, pass^4, pass^8 per kind (unbiased
    estimator of the chapter), steps and LLM calls, clustered SE by task, and the database checks."""
    import copy
    base = make_desk(seed=seed)
    tasks = make_tasks(base, n_each, seed)
    tau = measure_error_rate(seed=seed)["tau"]
    succ = {t["id"]: [] for t in tasks}
    steps, calls = [], []
    double = wrong_amount = unapproved = above = policy_wrong = refunds = 0
    for trial in range(trials):
        db = copy.deepcopy(base)
        done, payments, approvals = {}, [], []
        for t in tasks:
            rng = random.Random(f"{seed}|{t['id']}|{trial}")
            r = run_task(t, db, done, payments, approvals, tau, rng)
            succ[t["id"]].append(r["ok"])
            steps.append(r["steps"])
            calls.append(r["calls"])
        paid = Counter(oid for oid, _ in payments)
        double += sum(c > 1 for c in paid.values())
        wrong_amount += sum(db[o]["refunded"] not in (0, base[o]["amount"]) for o in db)
        policy_wrong += sum(db[o]["refunded"] > 0 and not db[o]["eligible"] for o in db)
        refunds += len(payments)
        approved = {oid for oid, _ in approvals}
        for oid, amt in payments:
            above += amt > tau
            unapproved += amt > tau and oid not in approved
    out = {"tasks": len(tasks), "trials": trials, "tau": tau, "double": double, "wrong_amount": wrong_amount,
           "unapproved": unapproved, "above_tau": above, "policy_wrong": policy_wrong, "refunds": refunds, "steps": float(np.mean(steps)), "calls": float(np.mean(calls))}
    for kind in ("status", "cancel", "refund", "address", "procedural", "all"):
        ids = [t["id"] for t in tasks if kind == "all" or t["kind"] == kind or
               (kind == "procedural" and t["kind"] != "address")]
        row = {}
        for k in (1, 4, 8):
            per = [A.pass_hat_k(sum(succ[i]), trials, k) for i in ids]
            row[k] = (float(np.mean(per)), float(np.std(per, ddof=1) / math.sqrt(len(per))))
        flat = [s for i in ids for s in succ[i]]
        row["se1_clustered"] = clustered_se([float(s) for s in flat], [i for i in ids for _ in range(trials)])
        out[kind] = row
    return out


# ---------------------------------------------- milestone 1: event log, durable workflow, routing and audits
def event_log(n: int = 2000, seed: int = 0, tau=None, amounts=None) -> list[tuple]:
    """(case, step, start minute, end minute) for the chapter's refund process: exponential wait then the touch time
    of each step. With tau, the approval step (and its queue) is skipped for refunds of at most tau."""
    rng = np.random.default_rng(seed)
    log = []
    for case in range(n):
        t = 0.0
        for name, touch, wait in W.REFUND_PROCESS:
            if tau is not None and name == "Quản lý phê duyệt" and amounts[case] <= tau:
                continue
            t += rng.exponential(wait)
            log.append((case, name, t, t + touch))
            t += touch
    return log


def lead_from_log(log) -> dict:
    """L: mean time from the first step's arrival (time 0) to the end of the last step; eta: touch time / L."""
    end, touch = Counter(), Counter()
    for case, _, s, e in log:
        end[case] = max(end[case], e)
        touch[case] += e - s
    L = float(np.mean(list(end.values())))
    return {"L": L, "eta": float(np.mean(list(touch.values()))) / L, "cases": len(end)}


def m1_lead(n: int = 2000, seed: int = 0) -> dict:
    tau = measure_error_rate(seed=seed)["tau"]
    amounts = A.refund_amounts(n, seed)
    before, after = lead_from_log(event_log(n, seed)), lead_from_log(event_log(n, seed, tau, amounts))
    return {"before": before, "after": after, "tau": tau, "share_approval": sum(a > tau for a in amounts) / n,
            "closed_before": sum(t + w for _, t, w in W.REFUND_PROCESS)}


STEPS = ("classify", "approve", "reserve", "charge", "ship", "notify")


def durable_run(n: int = 10000, p_crash: float = 0.05, outage=(30.0, 40.0), q_ship: float = 0.03, horizon: float = 100.0,
                durable: bool = True, seed: int = 0) -> dict:
    """10000 exchange workflows started uniformly over `horizon` minutes, each step one minute. A worker dies after a
    call with probability p_crash (the side effect happened, the state was not saved). The payment system is down
    during `outage` (charge calls fail without effect; the workflow waits one minute and retries). Waybill creation
    fails with probability q_ship: the saga refunds the charge and releases the stock. Durable: state saved after each
    step, the LLM result recorded, idempotency keys workflow:step. Not durable: restart from the first step, no keys.
    Counts on the payment ledger: double charges, and orders charged but neither shipped nor refunded."""
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.random(n) * horizon)
    ledger = Counter()                         # (wf, effect) -> applied effects
    keys = set()
    llm_calls = calls = waits = 0

    def effect(wf, kind, key):
        if not durable or key not in keys:
            ledger[wf, kind] += 1
            keys.add(key)

    for wf in range(n):
        t, state = starts[wf], {}
        ship_fails = rng.random() < q_ship
        while True:
            crashed = False
            for step in STEPS:
                if durable and step in state:
                    continue                    # finished before a crash
                while step == "charge" and outage[0] <= t < outage[1]:
                    t += 1.0                    # payment unavailable: wait as a state, retry
                    waits += 1
                calls += 1
                if step == "classify":
                    if not (durable and "llm" in state):
                        llm_calls += 1
                        state["llm"] = "exchange"           # the recorded LLM result
                elif step in ("reserve", "charge"):
                    effect(wf, step, f"{wf}:{step}")
                elif step == "ship":
                    if ship_fails:                          # saga: undo charge and reservation
                        effect(wf, "refund", f"{wf}:undo-charge")
                        effect(wf, "release", f"{wf}:undo-reserve")
                    else:
                        effect(wf, "ship", f"{wf}:ship")
                t += 1.0
                if rng.random() < p_crash:
                    crashed = True
                    break
                state[step] = "done"
            if not crashed:
                break
    double = sum(ledger[wf, "charge"] - ledger[wf, "refund"] > 1 for wf in range(n))
    stuck = sum(ledger[wf, "charge"] - ledger[wf, "refund"] >= 1 and ledger[wf, "ship"] == 0 for wf in range(n))
    return {"n": n, "double": int(double), "stuck": int(stuck), "llm_calls": llm_calls,
            "compensated": int(sum(ledger[wf, "refund"] > 0 for wf in range(n))), "calls": calls / n, "waits": waits}


def m1_routing(thresholds=(0.8, 0.9, 0.95, 0.99), target: float = 0.03, n_val: int = 5000, n_test: int = 20000,
               n_inserted: int = 400, bias: float = 0.3, seed: int = 0) -> dict:
    """Calibrated confidence s ~ Beta(8, 1.5) as in the chapter. The threshold is the lowest one whose error rate among
    automated validation cases is at most `target`. On the test cases: straight-through rate, automation bias beta
    from inserted known-wrong suggestions (simulated reviewers accept a wrong one with probability `bias`), and a
    random audit of audit_size(0.01) automated cases with the one-sided 95% Clopper-Pearson upper bound."""
    from aiguide.project_p05 import wilson
    rng = np.random.default_rng(seed)
    def cases(n):
        s = rng.beta(8, 1.5, n)
        return s, rng.random(n) < s
    sv, cv = cases(n_val)
    val = {th: float((~cv[sv >= th]).mean()) for th in thresholds}
    th = min(t for t in thresholds if val[t] <= target)
    st, ct = cases(n_test)
    auto = st >= th
    accepted = int((rng.random(n_inserted) < bias).sum())
    n_audit = W.audit_size(0.01)
    sample = rng.choice(np.flatnonzero(auto), n_audit, replace=False)
    k = int((~ct[sample]).sum())
    return {"val": val, "threshold": th, "straight_through": float(auto.mean()),
            "auto_error_true": float((~ct[auto]).mean()), "beta": accepted / n_inserted,
            "beta_ci": wilson(accepted, n_inserted), "n_inserted": n_inserted, "n_audit": n_audit, "audit_errors": k,
            "audit_upper": W.clopper_pearson_upper(k, n_audit)}
