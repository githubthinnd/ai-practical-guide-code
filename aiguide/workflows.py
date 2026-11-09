"""Business process automation with AI (chapter: Business Process Automation with AI).

Every experiment has a closed form that a simulation must reproduce: where the lead time of a process goes, how many
duplicate side effects three orchestration strategies produce under crashes, what a saga and a transactional outbox
guarantee, how a queue absorbs a downstream outage, how routing by model confidence and automation bias change the
error rate, and how many cases an audit needs. Pure Python and numpy.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def run_durable(steps, state, call, crashed):
    """Resume a workflow from its persisted state.

    steps: step names; state: dict persisted after each step;
    call(step, key) performs the side effect, idempotent by key;
    crashed() says whether the worker died after the call."""
    for step in steps:
        if state.get(step) == "done":
            continue                       # finished before a crash
        call(step, key=f"{state['id']}:{step}")
        if crashed():
            return False                      # restart from state
        state[step] = "done"                  # persist, then go on
    return True


def compensate(done_steps, undo):
    """Saga: undo the completed steps in reverse order."""
    for step in reversed(done_steps):
        undo[step]()


def route(confidence, threshold):
    """Automate when the model is confident enough, else human."""
    return "auto" if confidence >= threshold else "human"


def audit_size(max_rate, confidence=0.95):
    """Audited cases, all correct, to claim rate < max_rate."""
    n = math.log(1 - confidence) / math.log(1 - max_rate)
    return math.ceil(n)


# ---------------------------------------------- section 1: where the lead time goes
REFUND_PROCESS = [  # (step, touch minutes, mean wait in minutes before the step)
    ("Tiếp nhận và phân loại", 3, 120),
    ("Kiểm tra đơn hàng", 5, 240),
    ("Quản lý phê duyệt", 2, 960),
    ("Hoàn tiền trên hệ thống", 4, 60),
    ("Thông báo khách hàng", 1, 30),
]


def lead_time(process=REFUND_PROCESS, n: int = 20000, seed: int = 0, skip=(), skip_share: float = 1.0) -> dict:
    """Simulated lead time (touch plus exponential waits). Steps in `skip` are removed (touch and wait) for a share
    skip_share of the cases. Returns mean, median, p90 and the closed-form mean."""
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    closed = 0.0
    for name, touch, wait in process:
        removed = rng.random(n) < (skip_share if name in skip else 0.0)
        total += np.where(removed, 0.0, touch + rng.exponential(wait, n))
        share = skip_share if name in skip else 0.0
        closed += (1 - share) * (touch + wait)
    touch_total = sum(t for _, t, _ in process)
    return {"mean": float(total.mean()), "median": float(np.median(total)), "p90": float(np.quantile(total, 0.9)),
            "closed": closed, "touch": touch_total, "touch_share": touch_total / sum(t + w for _, t, w in process)}


def breakeven_accuracy(minutes_saved: float, cost_per_minute: float, error_cost: float) -> float:
    """Accuracy at which automating a step saves as much labor as its errors cost: 1 - labor / error cost."""
    return 1 - minutes_saved * cost_per_minute / error_cost


# ---------------------------------------------- section 2: orchestration under crashes
STEPS = ("reserve", "charge", "ship", "notify")


def simulate_orchestration(strategy: str, p: float, n: int = 20000, seed: int = 0) -> dict:
    """Each step's side effect is executed, then the worker crashes with probability p before recording it.
    naive: restart the workflow from the first step, calls are not idempotent (every call is a side effect).
    restart_idem: restart from the first step, calls carry an idempotency key (repeats are absorbed).
    durable: resume from persisted state with idempotency keys (run_durable).
    Returns side effects per workflow (should be 4), duplicate effects and calls per workflow."""
    rng = np.random.default_rng(seed)
    calls = effects = 0
    for wf in range(n):
        applied = set()
        state = {"id": wf}

        def call(step, key=None):
            nonlocal calls, effects
            calls += 1
            if strategy == "naive" or key not in applied:
                effects += 1
                applied.add(key)

        def crashed():
            return rng.random() < p

        if strategy == "durable":
            while not run_durable(STEPS, state, call, crashed):
                pass
        else:
            while True:
                ok = True
                for step in STEPS:
                    call(step, key=f"{wf}:{step}")
                    if crashed():
                        ok = False
                        break
                if ok:
                    break
    return {"effects": effects / n, "duplicates": (effects - 4 * n) / n, "calls": calls / n}


def orchestration_closed_form(strategy: str, p: float, k: int = 4) -> dict:
    """Expected calls per workflow. Restarting strategies: an attempt makes (1 - (1-p)^k)/p calls on average if it
    fails and k if it succeeds; the number of attempts is geometric with success (1-p)^k, so expected calls =
    (1 - (1-p)^k) / (p (1-p)^k). Durable: each step needs 1/(1-p) calls."""
    q = (1 - p) ** k
    calls = k / (1 - p) if strategy == "durable" else (1 - q) / (p * q)
    dup = calls - k if strategy == "naive" else 0.0
    return {"calls": calls, "duplicates": dup}


def saga_experiment(n: int = 20000, q: float = 0.03, seed: int = 0) -> dict:
    """Reserve stock, charge, then shipment creation fails with probability q (bad address). Without compensation the
    customer is charged and nothing ships; with a saga the charge is refunded and the stock released."""
    rng = np.random.default_rng(seed)
    out = {}
    for use_saga in (False, True):
        inconsistent = refunds = 0
        for _ in range(n):
            ledger = {"stock": 0, "charged": 0, "shipped": 0}
            done = []
            ledger["stock"] -= 1
            done.append("reserve")
            ledger["charged"] += 1
            done.append("charge")
            if rng.random() < q:                      # shipment fails
                if use_saga:
                    undo = {"reserve": lambda: ledger.__setitem__("stock", ledger["stock"] + 1),
                            "charge": lambda: ledger.__setitem__("charged", ledger["charged"] - 1)}
                    compensate(done, undo)
                    refunds += 1
            else:
                ledger["shipped"] += 1
            if ledger["charged"] != ledger["shipped"] or ledger["stock"] != -ledger["shipped"]:
                inconsistent += 1
        out["saga" if use_saga else "plain"] = {"inconsistent": inconsistent / n, "compensated": refunds / n}
    return out


def outbox_experiment(n: int = 100000, p_crash: float = 0.01, p_relay: float = 0.01, seed: int = 0) -> dict:
    """dual_write: commit the order, then publish the event; a crash in between (p_crash) loses the event.
    outbox: the event is committed with the order; a relay publishes it and marks it sent; a relay crash after
    publishing but before marking (p_relay) republishes it later (a duplicate, never a loss)."""
    rng = np.random.default_rng(seed)
    lost_dual = int((rng.random(n) < p_crash).sum())
    dup_outbox = int((rng.random(n) < p_relay).sum())
    return {"dual_write_lost": lost_dual / n, "outbox_lost": 0.0, "outbox_duplicates": dup_outbox / n}


# ---------------------------------------------- section 3: queues absorb outages
def outage_fluid(lam: float, mu: float, outage: float) -> dict:
    """Fluid model of a queue whose consumer stops for `outage` minutes: backlog lam*outage, drain time
    backlog / (mu - lam), longest wait max(outage, lam*outage/mu)."""
    backlog = lam * outage
    return {"backlog": backlog, "drain": backlog / (mu - lam), "max_wait": max(outage, backlog / mu),
            "sync_failed": backlog}


def outage_sim(lam: float = 100.0, mu: float = 120.0, outage: float = 30.0, horizon: float = 300.0,
               dt: float = 1 / 60, seed: int = 0) -> dict:
    """Discrete check with Poisson arrivals per second and a consumer that serves mu per minute when up."""
    rng = np.random.default_rng(seed)
    steps = int(horizon / dt)
    backlog = 0.0
    peak = 0.0
    drained_at = None
    for i in range(steps):
        t = i * dt
        backlog += rng.poisson(lam * dt)
        if t >= outage:
            backlog = max(0.0, backlog - mu * dt)
        peak = max(peak, backlog)
        if t > outage and drained_at is None and backlog < lam * dt + 1:
            drained_at = t - outage
    return {"peak": peak, "drain": drained_at}


# ---------------------------------------------- section 4: routing by confidence and automation bias
def routing_table(thresholds=(0.8, 0.9, 0.95, 0.99), a: float = 8.0, b: float = 1.5, human_error: float = 0.02,
                  bias: float = 0.3, n: int = 400000, seed: int = 0) -> dict:
    """Calibrated confidence s ~ Beta(a, b), so P(model correct | s) = s. Cases with s >= threshold are automated; the
    rest go to a human. Blind review: the human errs with probability human_error. Assisted review: the human sees the
    model's suggestion and, when it is wrong, accepts it with probability `bias` (otherwise catches it); when it is right,
    the human keeps it. Exact values by numerical integration, checked by Monte Carlo."""
    from scipy import integrate, stats

    dist = stats.beta(a, b)
    rng = np.random.default_rng(seed)
    s = rng.beta(a, b, n)
    correct = rng.random(n) < s
    out = {"model_error": float(1 - dist.mean())}
    for th in thresholds:
        auto = float(dist.sf(th))
        auto_err = integrate.quad(lambda x: (1 - x) * dist.pdf(x), th, 1)[0]
        human = 1 - auto
        wrong_low = integrate.quad(lambda x: (1 - x) * dist.pdf(x), 0, th)[0]   # cases sent to humans where model is wrong
        blind = auto_err + human * human_error
        assisted = auto_err + bias * wrong_low
        m = s >= th
        sim_auto_err = float(np.mean(m & ~correct))
        sim_assisted = sim_auto_err + float(np.mean((~m) & ~correct & (rng.random(n) < bias)))
        out[th] = {"auto": auto, "auto_error": auto_err, "human": human, "blind": blind, "assisted": assisted,
                   "sim_auto_error": sim_auto_err, "sim_assisted": sim_assisted, "wrong_sent": wrong_low}
    return out


# ---------------------------------------------- section 5: audits
def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    from scipy import stats

    if k >= n:
        return 1.0
    return float(stats.beta.ppf(confidence, k + 1, n - k))


def audit_table(max_rate: float = 0.01, errors=(0, 1, 2)) -> dict:
    """Smallest n such that k observed errors still give a one-sided 95% upper bound below max_rate."""
    out = {}
    for k in errors:
        n = k + 1
        while clopper_pearson_upper(k, n) >= max_rate:
            n += 1
        out[k] = n
    return out
