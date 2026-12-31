"""AI strategy and operating models (chapter: AI Strategy and Operating Models).

Strategy questions become computations with a known answer: which subset of projects maximizes expected value under a
budget (an exact knapsack), what pooling a central team does to waiting times (the M/M/c result of the system design
chapter), what a project is worth once costs, adoption and discounting are counted, and how much a naive before/after
comparison overstates an effect that we planted. All projects, costs and rates are illustrative assumptions.
NumPy in code/.venv.
"""
import math

import numpy as np


def best_portfolio(costs, values, budget):
    """Exact 0/1 knapsack by dynamic programming over integer
    costs: the subset with the largest total expected value
    whose total cost stays within the budget."""
    best = [(0.0, ())] * (budget + 1)
    for i, c in enumerate(costs):
        for b in range(budget, c - 1, -1):
            v, chosen = best[b - c]
            if v + values[i] > best[b][0]:
                best[b] = (v + values[i], chosen + (i,))
    return best[budget]


def npv(cash_flows, annual_rate):
    """Net present value of monthly cash flows (month 0 is
    now), discounted at an annual rate."""
    m = (1 + annual_rate) ** (1 / 12) - 1
    return sum(cf / (1 + m) ** t for t, cf in enumerate(cash_flows))


def bass_adoption(t, p, q):
    """Share of eventual users who have adopted by time t in
    the Bass model: innovation p, imitation q."""
    e = math.exp(-(p + q) * t)
    return (1 - e) / (1 + (q / p) * e)


def did(treat_before, treat_after, ctrl_before, ctrl_after):
    """Difference-in-differences: the treated group's change
    minus the control group's change over the same period."""
    return (treat_after - treat_before) - (ctrl_after - ctrl_before)


# ---------------------------------------------- 1. opportunity portfolio
PROJECTS = [  # (name, cost, success probability, value if successful): cost and value in hundred thousand dollars
    ("Chiến dịch giữ chân theo điểm rời bỏ", 3, 0.80, 12),
    ("Dự báo nhu cầu cho chuỗi cửa hàng", 4, 0.70, 14),
    ("Trợ lý hỏi đáp tài liệu nội bộ", 3, 0.75, 8),
    ("Kiểm tra lỗi bề mặt bằng ảnh", 5, 0.60, 20),
    ("Trích xuất dữ liệu hóa đơn", 2, 0.85, 5),
    ("Hệ gợi ý sản phẩm", 6, 0.50, 25),
    ("Tác tử tự động xử lý mọi khiếu nại", 9, 0.15, 90),
    ("Tự vận hành LLM thay API", 7, 0.40, 18),
]
BUDGET = 15


def portfolio_table(budget: int = BUDGET, sims: int = 100_000, seed: int = 0) -> dict:
    """Three ways of choosing within the budget: greedy by expected return per unit cost, greedy by value if successful
    ('moon shot'), and the exact knapsack on expected value. For each: projects, cost, expected net value, probability of a
    net loss and 5th percentile of the net value over `sims` draws of independent successes."""
    costs = [p[1] for p in PROJECTS]
    ev = [p[2] * p[3] for p in PROJECTS]
    net_ev = [e - c for e, c in zip(ev, costs)]

    def greedy(key):
        chosen, spent = [], 0
        for i in sorted(range(len(PROJECTS)), key=key):
            if spent + costs[i] <= budget:
                chosen.append(i)
                spent += costs[i]
        return tuple(sorted(chosen))

    plans = {"ratio": greedy(lambda i: -ev[i] / costs[i]), "moonshot": greedy(lambda i: -PROJECTS[i][3]),
             "optimal": tuple(sorted(best_portfolio(costs, net_ev, budget)[1]))}
    rng = np.random.default_rng(seed)
    win = rng.random((sims, len(PROJECTS))) < np.array([p[2] for p in PROJECTS])
    out = {}
    for name, idx in plans.items():
        idx = list(idx)
        payoff = (win[:, idx] * np.array([PROJECTS[i][3] for i in idx])).sum(1) - sum(costs[i] for i in idx)
        out[name] = {"projects": idx, "cost": sum(costs[i] for i in idx), "expected": sum(net_ev[i] for i in idx),
                     "p_loss": float((payoff < 0).mean()), "p5": float(np.quantile(payoff, 0.05))}
    return out


# ---------------------------------------------- 2. organisational models: pooling a central team
def team_wait(c: int, lam: float, mu: float) -> float:
    """Mean wait (weeks) before a request is picked up, M/M/c."""
    from aiguide.system_design import erlang_c
    return erlang_c(c, lam, mu) / (c * mu - lam)


def org_table(units: int = 4, lam: float = 1.6, mu: float = 1.0, per_unit: int = 2) -> dict:
    """Four business units, each sending `lam` requests a week; an engineer finishes `mu` a week. Embedded: each unit has
    its own team of `per_unit`. Central: one pooled team of units * per_unit serving all requests."""
    return {"utilisation": lam / (per_unit * mu), "embedded": team_wait(per_unit, lam, mu),
            "central": team_wait(units * per_unit, units * lam, mu)}


# ---------------------------------------------- 3 and 4. economics and adoption of a support assistant
ASSISTANT = {"build": 1_800, "run_fixed": 60, "per_ticket": 0.004, "tickets": 40_000, "saving_per_ticket": 0.025,
             "months": 36, "rate": 0.12}            # thousand dollars; tickets a month; annual discount rate


def assistant_flows(p: float, q: float, params=ASSISTANT) -> list:
    """Monthly net cash flows: the build cost in month 0, then each month the saving on the tickets handled by adopters
    (Bass share at mid-month) minus their variable cost and the fixed running cost (people, monitoring, compliance)."""
    out = [-params["build"]]
    for m in range(1, params["months"] + 1):
        share = bass_adoption(m - 0.5, p, q)
        handled = share * params["tickets"]
        out.append(handled * (params["saving_per_ticket"] - params["per_ticket"]) - params["run_fixed"])
    return out


def adoption_table(cases=((0.01, 0.30), (0.05, 0.30), (0.05, 0.50)), params=ASSISTANT) -> dict:
    """For each (p, q): month at which half the eventual users have adopted, NPV over 36 months, and payback month
    (first month the cumulative undiscounted cash flow turns positive)."""
    out = {}
    for p, q in cases:
        flows = assistant_flows(p, q, params)
        cum = np.cumsum(flows)
        half = np.log(2 + q / p) / (p + q)   # month at which bass_adoption reaches 0.5
        payback = next((m for m, v in enumerate(cum) if v > 0), None)
        out[(p, q)] = {"t50": float(half), "npv": npv(flows, params["rate"]), "payback": payback,
                       "share12": bass_adoption(12, p, q), "share36": bass_adoption(36, p, q)}
    return out


def steady_month(params=ASSISTANT) -> float:
    """Net monthly benefit at full adoption."""
    return params["tickets"] * (params["saving_per_ticket"] - params["per_ticket"]) - params["run_fixed"]


# ---------------------------------------------- 5. measuring value after deployment
def did_experiment(effect: float = -1.0, trend: float = -0.15, branches: int = 8, months: int = 24, start: int = 12,
                   noise: float = 0.6, seed: int = 0) -> dict:
    """Average handling time (minutes) per branch per month: 12 minus a company-wide trend each month (other improvements),
    plus seasonality, branch level and noise. Half the branches get the assistant from month `start`, cutting the time by
    `effect`. Estimates of the effect: naive after-minus-before on adopters, and difference-in-differences against the
    other branches; plus a placebo DiD on the months before the launch (should be about 0)."""
    rng = np.random.default_rng(seed)
    t = np.arange(months)
    level = rng.normal(0, 1, branches)
    season = 0.5 * np.sin(2 * np.pi * t / 12)
    y = 12 + level[:, None] + trend * t + season + rng.normal(0, noise, (branches, months))
    treated = np.arange(branches) < branches // 2
    y[treated, start:] += effect
    pre, post = slice(0, start), slice(start, months)
    tb, ta = y[treated, pre].mean(), y[treated, post].mean()
    cb, ca = y[~treated, pre].mean(), y[~treated, post].mean()
    half = start // 2
    placebo = did(y[treated, :half].mean(), y[treated, half:start].mean(), y[~treated, :half].mean(),
                  y[~treated, half:start].mean())
    return {"naive": ta - tb, "did": did(tb, ta, cb, ca), "placebo": placebo, "trend_part": trend * months / 2}


def did_seeds(seeds: int = 200, **kw) -> dict:
    runs = [did_experiment(seed=s, **kw) for s in range(seeds)]
    out = {}
    for k in ("naive", "did", "placebo"):
        v = np.array([r[k] for r in runs])
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
    return out
