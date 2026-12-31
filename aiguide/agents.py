"""AI agents (chapter: AI Agents).

No large model runs offline, so the agent's decisions are simulated by a policy with stated error rates: at each step
it takes the correct next action with probability p, makes an error the environment reports with probability e_det,
or makes an error that goes unnoticed with probability e_sil. Every design question of the chapter (closing the loop,
tool design, planning, memory, self-checking, workflows versus autonomy, voting, human approval, repeated-trial
evaluation) then has an exact answer computed by dynamic programming or a closed form, and the simulated help desk
(orders, cancellations, refunds) checks that answer. Pure Python and numpy.
"""
import math
import random
from collections import deque
from functools import lru_cache


# ---------------------------------------------- listings
def agent_loop(policy, env, goal, max_steps):
    """Reason-act loop: the policy picks an action from the
    goal and the history; the environment returns an
    observation, which is appended to the history."""
    history = []
    for _ in range(max_steps):
        action = policy(goal, history)
        if action == "finish":
            return env.check(goal), history
        history.append((action, env.step(action)))
    return False, history                 # step budget exhausted


def refund_tool(db, order_id, amount, key, done):
    """Refund with a strict contract: explicit errors instead of
    silent mistakes, and an idempotency key so that a retried
    call cannot pay twice."""
    if key in done:
        return done[key]                  # no second payment
    order = db.get(order_id)
    if order is None:
        return {"error": "unknown order"}
    if order["status"] != "delivered":
        return {"error": f"order is {order['status']}"}
    if amount != order["amount"] - order["refunded"]:
        return {"error": "amount must equal the refundable balance"}
    order["refunded"] += amount
    done[key] = {"ok": True, "refunded": amount}
    return done[key]


def plan(state, goal, actions):
    """Shortest plan by breadth-first search over sets of facts;
    each action has preconditions, an add list and a delete
    list (STRIPS)."""
    start, frontier, parent = frozenset(state), deque(), {}
    frontier.append(start)
    parent[start] = None
    while frontier:
        s = frontier.popleft()
        if goal <= s:
            steps = []
            while parent[s]:
                s, name = parent[s]
                steps.append(name)
            return steps[::-1]
        for name, (pre, add, delete) in actions.items():
            if pre <= s:
                t = (s - delete) | add
                if t not in parent:
                    parent[t] = (s, name)
                    frontier.append(t)
    return None


def pass_hat_k(c, n, k):
    """Unbiased estimate of pass^k for one task from c successes
    in n trials: the chance that k trials drawn without
    replacement all succeed."""
    return math.comb(c, k) / math.comb(n, k)


def needs_approval(amount, review_cost, error_rate):
    """Send a refund to a human when the expected loss of an
    unchecked mistake exceeds the cost of a review."""
    return error_rate * amount > review_cost


# ---------------------------------------------- 2. the reason-act loop: exact success probability
def loop_success(k: int, budget: int, p: float, e_det: float, e_sil: float, closed: bool = True) -> float:
    """Probability of completing k correct steps within `budget` actions. Each action is correct (progress) w.p. p,
    a reported error w.p. e_det, or a silent error w.p. e_sil (the task is then ruined). Closed loop: a reported error
    costs one action and the agent tries again. Open loop (a fixed plan executed blindly): any error ruins the task,
    so only the first k actions matter."""
    if not closed:
        return p ** k

    @lru_cache(None)
    def f(remaining_steps, left):
        if remaining_steps == 0:
            return 1.0
        if left < remaining_steps:
            return 0.0
        return p * f(remaining_steps - 1, left - 1) + e_det * f(remaining_steps, left - 1)
    return f(k, budget)


def loop_limit(k: int, p: float, e_sil: float) -> float:
    """Closed-loop success with unlimited budget: each step ends in progress before a silent error w.p. p/(p+e_sil)."""
    return (p / (p + e_sil)) ** k


def expected_actions(k: int, p: float, e_det: float, e_sil: float) -> float:
    """Expected actions per completed task (unlimited budget): k / (p + e_sil) actions until k outcomes that are not
    reported errors, conditioned on success has the same expectation since the number of attempts per step does not
    depend on which absorbing outcome ends it."""
    return k / (p + e_sil)


def simulate_loop(k: int, budget: int, p: float, e_det: float, e_sil: float, n: int = 100000,
                  seed: int = 0) -> float:
    rng = random.Random(seed)
    ok = 0
    for _ in range(n):
        done, steps = 0, 0
        while done < k and steps < budget:
            u = rng.random()
            steps += 1
            if u < p:
                done += 1
            elif u < p + e_det:
                continue
            else:
                break
        ok += done == k
    return ok / n


# ---------------------------------------------- 3. the help desk: tools, idempotency, strict versus loose schemas
def make_db(n: int = 200, seed: int = 0) -> dict:
    rng = random.Random(seed)
    statuses = ["placed", "shipped", "delivered", "delivered", "cancelled"]
    return {f"A{i:03d}": {"status": rng.choice(statuses), "amount": rng.choice([20, 35, 50, 80, 120, 250]),
                          "refunded": 0} for i in range(n)}


def loose_refund(db, order_id, amount):
    """The same tool without checks: any amount is paid, for any order status."""
    order = db.get(order_id)
    if order is None:
        return {"error": "unknown order"}
    order["refunded"] += amount
    return {"ok": True, "refunded": amount}


def tool_design_experiment(n_tickets: int = 2000, p_right: float = 0.9, seed: int = 0) -> dict:
    """One refund ticket per delivered order (1612 by default). The agent passes the right amount w.p. p_right; otherwise a
    wrong amount (a plausible mistake: the full price after a partial refund, or a typo). With the loose tool the
    mistake is paid silently; with the strict tool it returns an error and the agent retries (up to 3 attempts).
    Returns the share of tickets ending with a wrong payment and the mean number of tool calls."""
    rng = random.Random(seed)
    out = {}
    for kind in ("loose", "strict"):
        db = make_db(n_tickets * 2, seed)
        delivered = [k for k, o in db.items() if o["status"] == "delivered"][:n_tickets]
        wrong = calls = 0
        for oid in delivered:
            due = db[oid]["amount"]
            for attempt in range(3):
                calls += 1
                amt = due if rng.random() < p_right else due + rng.choice([-10, 10, 100])
                if kind == "loose":
                    loose_refund(db, oid, amt)
                    break
                r = refund_tool(db, oid, amt, key=f"{oid}:{attempt}:{amt}", done={})
                if "ok" in r:
                    break
            wrong += db[oid]["refunded"] != due
        out[kind] = {"wrong_payment": wrong / len(delivered), "calls": calls / len(delivered), "tickets": len(delivered)}
    return out


# ---------------------------------------------- 4. planning, memory and self-checking
HELP_DESK_ACTIONS = {
    "lookup_order":     (frozenset(), frozenset({"order_known"}), frozenset()),
    "check_delivered":  (frozenset({"order_known"}), frozenset({"eligible"}), frozenset()),
    "request_approval": (frozenset({"eligible"}), frozenset({"approved"}), frozenset()),
    "refund":           (frozenset({"eligible", "approved"}), frozenset({"refunded"}), frozenset()),
    "reply":            (frozenset({"refunded"}), frozenset({"customer_informed"}), frozenset()),
    "escalate":         (frozenset(), frozenset({"handed_over"}), frozenset({"order_known"})),
}


def memory_experiment(n_turns: int = 200, n_queries: int = 400, window: int = 20, summary_slots: int = 30,
                      seed: int = 0) -> dict:
    """A long conversation: at each turn the customer states one new fact (a key and a value). Later queries ask for
    the value of a fact of a given age. Three memories: the last `window` turns kept verbatim; a running summary that
    keeps `summary_slots` facts and, when full, drops a random one; and retrieval over all past turns (exact key
    match). Recall by fact age bucket."""
    rng = random.Random(seed)
    buckets = [(1, 20), (21, 50), (51, 100), (101, 170)]
    res = {m: {b: [0, 0] for b in buckets} for m in ("window", "summary", "retrieval")}
    for q in range(n_queries):
        summary = []
        for t in range(n_turns):
            summary.append(t)
            if len(summary) > summary_slots:
                summary.pop(rng.randrange(len(summary)))
        age = rng.randint(1, 170)                     # facts stated after the summary filled up
        fact = n_turns - age
        b = next(x for x in buckets if x[0] <= age <= x[1])
        hits = {"window": age <= window, "summary": fact in summary, "retrieval": True}
        for m, h in hits.items():
            res[m][b][0] += h
            res[m][b][1] += 1
    return {m: {b: (v[0] / v[1] if v[1] else None) for b, v in d.items()} for m, d in res.items()}


def summary_survival(age: int, slots: int) -> float:
    """Probability that a fact stated `age` turns ago is still in a random-eviction summary of `slots` facts, when
    the summary was already full: every turn, including the one that stated the fact, adds one fact and evicts one
    of the slots + 1 uniformly."""
    return (slots / (slots + 1)) ** age


def verified_retry(p: float, sens: float, fpr: float, attempts: int) -> dict:
    """Self-checking with a verifier: each attempt is correct w.p. p; the verifier accepts a correct answer w.p. sens
    and a wrong one w.p. fpr. The agent stops at the first accepted answer, or returns its last answer after
    `attempts` tries. Exact probability that the returned answer is correct, and expected attempts."""
    acc_c, acc_w = p * sens, (1 - p) * fpr
    rej = 1 - acc_c - acc_w
    correct, expected = 0.0, 0.0
    for t in range(1, attempts + 1):
        reach = rej ** (t - 1)
        if t < attempts:
            correct += reach * acc_c
            expected += t * reach * (acc_c + acc_w)
        else:
            correct += reach * p                    # last attempt is returned whatever the verifier says
            expected += t * reach
    return {"correct": correct, "attempts": expected}


# ---------------------------------------------- 5. workflow versus autonomous agent
def workflow_vs_agent(classify_acc: float = 0.95, reply_ok: float = 0.98, p: float = 0.9, e_det: float = 0.07,
                      e_sil: float = 0.03, steps: dict | None = None, budget: int = 10) -> dict:
    """Exact success per ticket type. Workflow: an LLM router picks the type (accuracy classify_acc), deterministic
    code runs the procedure, an LLM writes the reply (correct w.p. reply_ok). Agent: the closed loop of
    `loop_success` must take every step of the procedure itself. Also LLM calls per ticket."""
    steps = steps or {"status": 2, "cancel": 3, "refund": 5}
    out = {}
    for t, k in steps.items():
        wf = classify_acc * reply_ok
        ag = loop_success(k + 1, budget, p, e_det, e_sil)          # + the final reply as one more step
        out[t] = {"workflow": wf, "agent": ag, "workflow_calls": 2,
                  "agent_calls": expected_actions(k + 1, p, e_det, e_sil)}
    return out


def unseen_ticket(classify_acc: float = 0.95, coverage: float = 0.8, agent_success: float = 0.6) -> dict:
    """When a share 1 - coverage of tickets has no predefined procedure: the workflow routes them to a human (counted
    as not automated); the agent attempts them with success agent_success."""
    return {"workflow_automated": coverage * classify_acc, "agent_on_unseen": agent_success}


# ---------------------------------------------- 6. multi-agent voting with correlated errors
def majority(p: float, m: int) -> float:
    """Majority of m independent voters, each right w.p. p (m odd)."""
    return sum(math.comb(m, i) * p ** i * (1 - p) ** (m - i) for i in range(m // 2 + 1, m + 1))


def correlated_majority(p: float, m: int, rho: float) -> float:
    """With probability rho all agents copy one shared answer (correlated failure, e.g. the same model and prompt);
    otherwise they vote independently."""
    return rho * p + (1 - rho) * majority(p, m)


def simulate_votes(p: float, m: int, rho: float, n: int = 100000, seed: int = 0) -> float:
    rng = random.Random(seed)
    ok = 0
    for _ in range(n):
        if rng.random() < rho:
            ok += rng.random() < p
        else:
            ok += sum(rng.random() < p for _ in range(m)) > m // 2
    return ok / n


# ---------------------------------------------- 7. human approval threshold
def approval_cost(tau: float, review_cost: float, error_rate: float, amounts) -> float:
    """Expected cost per refund when refunds above tau go to a human (review cost; mistakes caught) and the others
    are paid automatically (a mistake loses the amount, w.p. error_rate)."""
    a = list(amounts)
    return sum(review_cost if x > tau else error_rate * x for x in a) / len(a)


def refund_amounts(n: int = 20000, seed: int = 0):
    """Refund amounts (in dollars): lognormal, median about 40, long right tail."""
    rng = random.Random(seed)
    return [round(math.exp(rng.gauss(math.log(40), 1.0)), 2) for _ in range(n)]


def approval_experiment(review_cost: float = 2.0, error_rate: float = 0.02, taus=(0, 25, 50, 100, 200, 400, 1e9)):
    amounts = refund_amounts()
    rows = []
    for tau in taus:
        rows.append((tau, approval_cost(tau, review_cost, error_rate, amounts),
                     sum(x > tau for x in amounts) / len(amounts)))
    return {"rows": rows, "tau_star": review_cost / error_rate,
            "cost_star": approval_cost(review_cost / error_rate, review_cost, error_rate, amounts)}


# ---------------------------------------------- 8. evaluating agents: pass^k
def pass_k_population(ps, k: int) -> float:
    """Exact pass^k of an agent whose per-task success probabilities are ps: mean of p_i^k."""
    return sum(p ** k for p in ps) / len(ps)


def two_agents(n_tasks: int = 100, seed: int = 0) -> dict:
    """Two agents with the same mean success 0.7: A is consistent (every task 0.7); B is all-or-nothing on most
    tasks (70% of tasks 0.95, 30% of tasks ~0.117). Exact pass^k for k = 1, 2, 4, 8."""
    a = [0.7] * n_tasks
    hi, lo = 0.95, (0.7 - 0.7 * 0.95) / 0.3
    b = [hi] * int(0.7 * n_tasks) + [lo] * (n_tasks - int(0.7 * n_tasks))
    return {"lo": lo, "A": {k: pass_k_population(a, k) for k in (1, 2, 4, 8)},
            "B": {k: pass_k_population(b, k) for k in (1, 2, 4, 8)}}


def estimator_check(n_trials: int = 8, k: int = 4, reps: int = 2000, seed: int = 0) -> dict:
    """Mean of the unbiased estimator over repeated evaluations of agent B (n_trials per task), compared with the
    exact pass^k, and the naive estimate (mean success)^k."""
    rng = random.Random(seed)
    tasks = two_agents()
    hi, lo = 0.95, tasks["lo"]
    ps = [hi] * 70 + [lo] * 30
    est, naive = [], []
    for _ in range(reps):
        cs = [sum(rng.random() < p for _ in range(n_trials)) for p in ps]
        est.append(sum(pass_hat_k(c, n_trials, k) for c in cs) / len(cs))
        naive.append((sum(cs) / (n_trials * len(cs))) ** k)
    return {"exact": pass_k_population(ps, k), "unbiased": sum(est) / reps, "naive": sum(naive) / reps}


def loop_curve(k: int = 5, budgets=range(5, 16), p: float = 0.9, e_det: float = 0.07, e_sil: float = 0.03) -> list:
    """(budget, closed-loop success) rounded to 4 decimals, for the figure."""
    return [(b, round(loop_success(k, b, p, e_det, e_sil), 4)) for b in budgets]
