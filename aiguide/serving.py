"""Model deployment and serving (chapter: Model Deployment and Serving).

Every experiment has a known answer: arrival processes, service times, stalls, error rates and demand curves are set
by hand, so the queue a service builds, the requests a canary exposes, the replicas an autoscaler should have run and
the latency a load tester should report are known, and the simulation is checked against them. The queueing results of
the system-design chapter (aiguide.system_design) and the roofline model of the LLM-inference chapter are reused, not
re-derived. All rates, durations and prices are illustrative assumptions stated in the chapter. Requires numpy.
"""
import heapq
import math

import numpy as np


# ---------------------------------------------- listings
def fifo(arrive, service, c):
    """Finish times of jobs served first come, first served
    by `c` identical servers; `arrive` must be sorted."""
    free = [0.0] * c
    done = np.empty(len(arrive))
    for i, (a, s) in enumerate(zip(arrive, service)):
        start = max(a, heapq.heappop(free))
        done[i] = start + s
        heapq.heappush(free, done[i])
    return done


def per_arm(p0, p1, z_a=1.645, z_b=1.282):
    """Requests needed in each arm to tell an error rate p1
    from p0 (one-sided level 5%, power 90% by default)."""
    pbar = (p0 + p1) / 2
    num = (z_a * math.sqrt(2 * pbar * (1 - pbar))
           + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1)))
    return math.ceil((num / (p1 - p0)) ** 2)


def desired(replicas, used, target):
    """Autoscaler rule: scale the replica count so that the
    measured utilization `used` returns to `target`."""
    return max(1, math.ceil(replicas * used / target))


class TokenBucket:
    """Allow `rate` requests per second on average and bursts
    of up to `burst`; tokens refill continuously."""

    def __init__(self, rate, burst):
        self.rate, self.burst = rate, burst
        self.tokens, self.last = burst, 0.0

    def allow(self, t):
        self.tokens = min(self.burst,
                          self.tokens + (t - self.last) * self.rate)
        self.last = t
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


# ---------------------------------------------- helpers
def poisson_arrivals(rate_fn, horizon: float, peak: float, rng) -> np.ndarray:
    """Arrival times of a Poisson process with time-varying rate `rate_fn` (vectorized) on [0, horizon), by thinning a
    process of rate `peak` >= max rate."""
    n = rng.poisson(peak * horizon)
    t = np.sort(rng.uniform(0, horizon, n))
    return t[rng.random(n) < rate_fn(t) / peak]


# ---------------------------------------------- 1. serving patterns: a burst against sync and async
BASE, BURST, BURST_START, BURST_LEN, HORIZON = 50.0, 200.0, 100.0, 60.0, 600.0   # requests/s, seconds
SERVICE, WORKERS, TIMEOUT = 0.05, 4, 1.0                                         # 50 ms, replicas, client timeout


def burst_rate(t):
    return np.where((t >= BURST_START) & (t < BURST_START + BURST_LEN), BURST, BASE)


def burst_experiment(seed: int = 0) -> dict:
    """The same 4 replicas (capacity 80 requests/s, service 50 ms exponential) under a 60-second burst of 200
    requests/s on a base of 50. Synchronous: the client gives up after 1 s, so a request whose response time exceeds 1 s
    fails (the server still does the work). Asynchronous: requests go to a queue and every one is eventually completed.
    Returns the share of requests failing (sync), overall and among requests sent during the burst, the largest
    completion delay and the time the async backlog takes to drain after the burst, and the fluid-model predictions
    (backlog (burst - capacity) * duration, drained at capacity - base)."""
    rng = np.random.default_rng(seed)
    arrive = poisson_arrivals(burst_rate, HORIZON, BURST, rng)
    done = fifo(arrive, rng.exponential(SERVICE, len(arrive)), WORKERS)
    resp = done - arrive
    in_burst = (arrive >= BURST_START) & (arrive < BURST_START + BURST_LEN)
    after = arrive >= BURST_START
    last_late = arrive[after & (resp > 2 * TIMEOUT)].max()    # last arrival still delayed by the backlog
    cap = WORKERS / SERVICE
    backlog = (BURST - cap) * BURST_LEN
    return {"n": int(len(arrive)), "fail_all": float(np.mean(resp > TIMEOUT)), "fail_burst": float(np.mean(resp[in_burst] > TIMEOUT)),
            "max_delay": float(resp.max()), "drain": float(last_late - (BURST_START + BURST_LEN)),
            "fluid_backlog": backlog, "fluid_drain": backlog / (cap - BASE), "fluid_max_delay": backlog / cap,
            "capacity": cap}


# ---------------------------------------------- 2. a prediction service: dynamic batching
OVERHEAD, PER_ITEM, MAX_BATCH = 0.008, 0.001, 32   # seconds per batch, per item; largest batch


def batching_sim(lam: float, batching: bool, n: int = 40_000, seed: int = 0) -> dict:
    """One replica, Poisson arrivals at rate `lam`. A batch of b requests takes OVERHEAD + PER_ITEM * b seconds.
    Without batching every request is its own batch. With dynamic batching, whenever the replica becomes free it takes
    every waiting request, up to MAX_BATCH (no extra waiting window). Returns p50 and p99 latency (ms), the mean batch
    size and the achieved throughput; latencies are inf when the load exceeds capacity."""
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1 / lam, n))
    cap = 1 / (OVERHEAD + PER_ITEM) if not batching else MAX_BATCH / (OVERHEAD + PER_ITEM * MAX_BATCH)
    if lam >= cap:
        return {"p50": math.inf, "p99": math.inf, "batch": float(MAX_BATCH if batching else 1), "capacity": cap}
    lat = np.empty(n)
    t, i, sizes = 0.0, 0, []
    while i < n:
        t = max(t, arrive[i])
        j = i + 1
        if batching:
            j = min(n, max(i + 1, int(np.searchsorted(arrive, t, side="right"))), i + MAX_BATCH)
        t += OVERHEAD + PER_ITEM * (j - i)
        lat[i:j] = t - arrive[i:j]
        sizes.append(j - i)
        i = j
    warm = n // 10
    return {"p50": float(np.quantile(lat[warm:], 0.5)) * 1000, "p99": float(np.quantile(lat[warm:], 0.99)) * 1000,
            "batch": float(np.mean(sizes[len(sizes) // 10:])), "capacity": cap}


def batching_table(loads=(50.0, 100.0, 300.0, 600.0)) -> list:
    return [{"lam": lam, "single": batching_sim(lam, False), "dynamic": batching_sim(lam, True)} for lam in loads]


# ---------------------------------------------- 3. release strategies: canary size against exposure
P_GOOD, P_BAD, RATE = 0.01, 0.02, 100.0          # error rate of the current and of a bad release; requests/s
ALERT = 120.0                                    # seconds for an alert to fire on a loud failure (every request fails)


def canary_table(fractions=(0.01, 0.05, 0.2, 0.5)) -> dict:
    """For a canary taking a share f of the traffic, with a concurrent control of the same size: requests per arm for
    the test, time to the decision, extra failed requests caused by a subtly bad release before the decision
    (n * (P_BAD - P_GOOD)), and failed requests caused by a loudly bad release (every canary request fails) before the
    alert fires."""
    n = per_arm(P_GOOD, P_BAD)
    rows = []
    for f in fractions:
        rows.append({"f": f, "minutes": n / (f * RATE) / 60, "subtle_harm": n * (P_BAD - P_GOOD),
                     "loud_harm": f * RATE * ALERT})
    return {"n": n, "rows": rows, "big_bang_loud": RATE * ALERT}


def canary_sim(releases: int = 4000, seed: int = 0) -> dict:
    """Simulated canary decisions: half of the releases are good (error rate P_GOOD), half bad (P_BAD). Each draws
    `per_arm` requests in the canary and in the control, and is rolled back when a one-sided two-proportion z test is
    significant at 5%. Returns the share of good releases wrongly rolled back and of bad releases wrongly kept."""
    rng = np.random.default_rng(seed)
    n = per_arm(P_GOOD, P_BAD)
    bad = np.arange(releases) % 2 == 1
    canary = rng.binomial(n, np.where(bad, P_BAD, P_GOOD))
    control = rng.binomial(n, P_GOOD, releases)
    pool = (canary + control) / (2 * n)
    z = (canary - control) / n / np.sqrt(np.maximum(pool * (1 - pool) * 2 / n, 1e-12))
    rollback = z > 1.645
    return {"false_rollback": float(rollback[~bad].mean()), "missed": float((~rollback[bad]).mean())}


# ---------------------------------------------- 4. self-hosting an LLM: the roofline of the LLM-inference chapter
WEIGHTS, KV_SEQ, BANDWIDTH, GPU_HOUR = 1.34e10, 2 ** 30, 2e12, 2.0   # bytes, bytes per 2048-token sequence, B/s, USD


def tpot(b: int) -> float:
    """Seconds per decode step for b sequences (memory-bound roofline of the LLM-inference chapter)."""
    return (WEIGHTS + b * KV_SEQ) / BANDWIDTH


def selfhost(slo_tpot: float = 0.030, peak: float = 20_000.0, mean_share: float = 0.4, api_per_m: float = 0.60) -> dict:
    """GPUs for a peak of `peak` output tokens/s under a TPOT objective; cost per million tokens at full use and at the
    actual average load (`mean_share` of the peak, a daily cycle); the API price at which the two break even; and the
    average load (tokens/s) at which a single GPU beats the API."""
    b = math.floor((slo_tpot * BANDWIDTH - WEIGHTS) / KV_SEQ)
    per_gpu = b / tpot(b)
    gpus = math.ceil(peak / per_gpu)
    full = GPU_HOUR / (3600 * per_gpu) * 1e6
    tokens_day = peak * mean_share * 86400
    actual = gpus * GPU_HOUR * 24 / tokens_day * 1e6
    return {"b": b, "tpot_ms": tpot(b) * 1000, "per_gpu": per_gpu, "gpus": gpus, "full": full, "actual": actual,
            "day_cost": gpus * GPU_HOUR * 24, "api_day": tokens_day / 1e6 * api_per_m,
            "one_gpu_breakeven": GPU_HOUR / 3600 / (api_per_m / 1e6)}


# ---------------------------------------------- 5. autoscaling under a daily cycle and a flash crowd
MU_R, SLO_P95, TARGET = 20.0, 0.2, 0.6     # requests/s per replica, p95 objective (s), target utilization


def demand(minute: np.ndarray, spike: bool = True) -> np.ndarray:
    """Requests per second in each minute of a day: a daily cycle between 20 and 100 with its peak at 15:00, plus a
    flash crowd that multiplies the load by 2.5 from 20:00 to 20:15 (reached within one minute)."""
    h = minute / 60
    lam = 20 + 80 * (1 - np.cos(2 * np.pi * (h - 3) / 24)) / 2
    if spike:
        lam = np.where((minute >= 1200) & (minute < 1215), lam * 2.5, lam)
    return lam


def need(lam: float) -> int:
    """Fewest replicas whose M/M/c p95 meets SLO_P95 at load `lam` (system-design chapter)."""
    from aiguide.system_design import p95
    c = max(1, math.floor(lam / MU_R) + 1)
    while p95(c, lam, MU_R) > SLO_P95:
        c += 1
    return c


def violated(c: int, lam: float) -> bool:
    from aiguide.system_design import p95
    return lam >= c * MU_R or p95(c, lam, MU_R) > SLO_P95


def autoscale_experiment(cold: int = 3, down_window: int = 10) -> dict:
    """Minute-by-minute replica counts over one day under four policies, scored by replica-hours and by the share of
    requests served in minutes that miss the p95 objective (each minute treated as a steady M/M/c queue). static-peak:
    enough for the day's highest load, spike included. static-cycle: enough for the daily peak, unaware of the spike.
    reactive: every minute apply `desired` to the previous minute's load; new replicas serve after `cold` minutes;
    scaling down waits until the desired count has stayed lower for `down_window` minutes. scheduled: reactive, with a
    floor equal to what yesterday's load (no spike) needed at the same minute."""
    minutes = np.arange(1440)
    lam = demand(minutes)
    base = demand(minutes, spike=False)
    needed = np.array([need(x) for x in lam])
    floor = np.array([need(x) for x in base])
    out = {"oracle_hours": float(needed.sum() / 60)}
    plans = {"static-peak": np.full(1440, needed.max()), "static-cycle": np.full(1440, floor.max())}
    for name, use_floor in (("reactive", False), ("scheduled", True)):
        ready = np.zeros(1440, int)
        cur = int(floor[0])
        pending = []                                   # (minute ready, count)
        low_since = None
        for m in range(1440):
            cur += sum(k for t, k in pending if t == m)
            pending = [(t, k) for t, k in pending if t > m]
            observed = lam[m - 1] if m > 0 else lam[0]
            want = desired(cur, observed / (cur * MU_R), TARGET)
            if use_floor:
                want = max(want, int(floor[m]))
            coming = sum(k for _, k in pending)
            if want > cur + coming:
                pending.append((m + cold, want - cur - coming))
                low_since = None
            elif want < cur:
                low_since = m if low_since is None else low_since
                if m - low_since >= down_window:
                    cur, low_since = want, None
            else:
                low_since = None
            ready[m] = cur
        plans[name] = ready
    for name, c in plans.items():
        bad = np.array([violated(int(ci), float(li)) for ci, li in zip(c, lam)])
        spike = (minutes >= 1200) & (minutes < 1230)
        out[name] = {"hours": float(c.sum() / 60), "bad_minutes": int(bad.sum()), "bad_spike": int(bad[spike].sum()),
                     "bad_small": int(bad[~spike & (c <= 2)].sum()),
                     "bad_share": float(lam[bad].sum() / lam.sum()), "max": int(c.max())}
    out["plans"] = {k: v.tolist() for k, v in plans.items()}
    out["needed"] = needed.tolist()
    out["peak_need"] = int(needed.max())
    out["cycle_need"] = int(floor.max())
    out["spike_need"] = int(needed[1200:1215].max())
    return out


# ---------------------------------------------- 6. quotas and abuse
NORMAL_CLIENTS, NORMAL_RATE, ABUSER_RATE, REPLICAS6 = 10, 8.0, 100.0, 6
LIMIT_RATE, LIMIT_BURST, QUEUE_LIMIT = 10.0, 20, 50


def abuse_experiment(horizon: float = 300.0, seed: int = 0) -> dict:
    """Ten normal clients at 8 requests/s each and one abusive client at 100 requests/s share 6 replicas (120
    requests/s, service 50 ms exponential). Policies: none; load shedding (a request is rejected when more than
    QUEUE_LIMIT requests are waiting); a token bucket per client (10 requests/s, burst 20). Returns, per policy, the
    normal clients' p95 latency (ms) and rejected share, and the abuser's rejected share."""
    rng = np.random.default_rng(seed)
    times, who = [], []
    for k in range(NORMAL_CLIENTS + 1):
        rate = ABUSER_RATE if k == NORMAL_CLIENTS else NORMAL_RATE
        t = np.cumsum(rng.exponential(1 / rate, int(rate * horizon * 1.2)))
        t = t[t < horizon]
        times.append(t)
        who.append(np.full(len(t), k))
    order = np.argsort(np.concatenate(times), kind="stable")
    arrive = np.concatenate(times)[order]
    client = np.concatenate(who)[order]
    work = rng.exponential(1 / MU_R, len(arrive))
    abuser = client == NORMAL_CLIENTS
    out = {}
    for policy in ("none", "shed", "bucket"):
        keep = np.ones(len(arrive), bool)
        if policy == "bucket":
            buckets = [TokenBucket(LIMIT_RATE, LIMIT_BURST) for _ in range(NORMAL_CLIENTS + 1)]
            keep = np.array([buckets[c].allow(t) for t, c in zip(arrive, client)])
        if policy == "shed":
            free = [0.0] * REPLICAS6
            starts = []                                 # start times of admitted requests still waiting or later
            resp = np.full(len(arrive), np.nan)
            for i, (a, s) in enumerate(zip(arrive, work)):
                while starts and starts[0] <= a:
                    heapq.heappop(starts)
                if len(starts) > QUEUE_LIMIT:
                    keep[i] = False
                    continue
                st = max(a, heapq.heappop(free))
                heapq.heappush(free, st + s)
                heapq.heappush(starts, st)
                resp[i] = st + s - a
        else:
            resp = np.full(len(arrive), np.nan)
            idx = np.flatnonzero(keep)
            resp[idx] = fifo(arrive[idx], work[idx], REPLICAS6) - arrive[idx]
        normal = ~abuser & keep
        out[policy] = {"p95_normal": float(np.quantile(resp[normal], 0.95)) * 1000,
                       "rejected_normal": float(1 - keep[~abuser].mean()), "rejected_abuser": float(1 - keep[abuser].mean())}
    from aiguide.system_design import p95
    out["formula_p95_normal_only"] = p95(REPLICAS6, NORMAL_CLIENTS * NORMAL_RATE, MU_R) * 1000
    out["formula_p95_limited"] = p95(REPLICAS6, NORMAL_CLIENTS * NORMAL_RATE + LIMIT_RATE, MU_R) * 1000
    return out


# ---------------------------------------------- 7. load testing: coordinated omission
LT_SERVICE, LT_RATE, STALL, STALL_EVERY = 0.010, 50.0, 1.0, 10.0   # 10 ms, requests/s, a 1 s pause every 10 s


def stalled_server(arrive: np.ndarray) -> np.ndarray:
    """Finish times on one server with 10 ms service that freezes for STALL seconds at the start of every STALL_EVERY
    seconds (a garbage-collection pause): work cannot start or continue during a pause."""
    done = np.empty(len(arrive))
    t = 0.0
    for i, a in enumerate(arrive):
        t = max(t, a)
        if t % STALL_EVERY < STALL:
            t = (t // STALL_EVERY) * STALL_EVERY + STALL
        end = t + LT_SERVICE
        if end > (t // STALL_EVERY + 1) * STALL_EVERY:     # runs into the next pause
            end += STALL
        t = end
        done[i] = t
    return done


def coordinated_omission(horizon: float = 300.0, seed: int = 0) -> dict:
    """True latency under open-loop Poisson arrivals at 50 requests/s, against what a closed-loop tester reports: one
    connection that sends a request every 20 ms but waits for the previous response before sending the next, timing
    each request from its actual send time. The corrected tester times each request from its intended send time.
    Percentiles in ms, and the stalled share of time."""
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1 / LT_RATE, int(LT_RATE * horizon * 1.2)))
    arrive = arrive[arrive < horizon]
    true = stalled_server(arrive) - arrive
    intended = np.arange(0, horizon, 1 / LT_RATE)
    sent, measured, corrected = [], [], []
    t = 0.0
    for s in intended:
        start = max(s, t)
        end = stalled_server(np.array([start]))[0]   # the server is idle apart from this connection
        sent.append(start)
        measured.append(end - start)
        corrected.append(end - s)
        t = end
    q = lambda x, p: float(np.quantile(x, p)) * 1000
    measured, corrected = np.array(measured), np.array(corrected)
    return {"true": {p: q(true, p) for p in (0.5, 0.99, 0.999)},
            "closed": {p: q(measured, p) for p in (0.5, 0.99, 0.999)},
            "corrected": {p: q(corrected, p) for p in (0.5, 0.99, 0.999)},
            "stalled_share": STALL / STALL_EVERY, "closed_requests": len(measured), "open_requests": len(arrive),
            "closed_sent": int(np.sum(np.array(sent) < horizon))}


# ---------------------------------------------- SLO and error budget
def error_budget(slo: float = 0.999, days: int = 30) -> dict:
    """Minutes of full outage the budget allows, and the hours a burn rate b takes to spend 2% of it."""
    minutes = (1 - slo) * days * 24 * 60
    return {"minutes": minutes, "burn_2pct_1h": 0.02 * days * 24 / 1.0}


# ---------------------------------------------- figure coordinates
def burst_points(step: float = 10.0) -> list:
    """Mean response time (s, one decimal) of the requests arriving in each `step`-second window of the burst
    experiment, from 0 to 450 s."""
    rng = np.random.default_rng(0)
    arrive = poisson_arrivals(burst_rate, HORIZON, BURST, rng)
    resp = fifo(arrive, rng.exponential(SERVICE, len(arrive)), WORKERS) - arrive
    out = []
    for t0 in np.arange(0, 450, step):
        m = (arrive >= t0) & (arrive < t0 + step)
        out.append((int(t0 + step / 2), round(float(resp[m].mean()), 1)))
    return out


def autoscale_points(start: int = 1170, stop: int = 1260, step: int = 3) -> dict:
    """Replicas needed and replicas serving under the reactive and scheduled policies, minutes `start` to `stop`."""
    r = autoscale_experiment()
    ms = range(start, stop + 1, step)
    return {k: [(m, int(v[m])) for m in ms] for k, v in
            (("needed", r["needed"]), ("reactive", r["plans"]["reactive"]), ("scheduled", r["plans"]["scheduled"]))}
