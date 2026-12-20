"""Capstone project: a reference solution of P10 (chapter: Capstone Project).

The system: a retention assistant for Công ty Mẫu. A churn model scores the P01 customers; customers above the break-even
probability (within the call-centre capacity) receive an offer whose message an LLM drafts and a reviewer approves. Every
phase reuses the functions of earlier chapters and has a known answer: the P01 generator's true churn probabilities give
the expected profit of every policy exactly; risks, judge correction, sample sizes and costs are closed-form or Monte Carlo
on stated assumptions. All money is in thousand dong; all business quantities are illustrative assumptions.
"""
import math

import numpy as np

from aiguide.framing import COST, SAVE, VALUE, break_even, expected_profit, fit_lr, p01_arrays, split


# ---------------------------------------------- listings
def capacity_policy(score, capacity, threshold):
    """Contact the highest-scoring customers, at most `capacity`
    of them, and only those whose score exceeds `threshold`."""
    order = np.argsort(-score)
    contact = np.zeros(len(score), bool)
    top = order[:capacity]
    contact[top[score[top] > threshold]] = True
    return contact


def bootstrap_uplift(p, a, b, reps=2000, seed=0):
    """Bootstrap interval of the expected-profit difference
    between contact policies a and b (true probabilities p)."""
    rng = np.random.default_rng(seed)
    gain = SAVE * p * VALUE - COST            # profit of one contact
    d = gain * (a.astype(float) - b.astype(float))
    n = len(p)
    stats = [d[rng.integers(0, n, n)].sum() for _ in range(reps)]
    return float(d.sum()), np.percentile(stats, [2.5, 97.5]).tolist()


def risk_register_mc(risks, sims=100_000, seed=0):
    """Expected annual loss of each risk with a 90% interval,
    drawing probability and impact log-uniformly in ranges."""
    rng = np.random.default_rng(seed)
    out = []
    for name, (p_lo, p_hi), (i_lo, i_hi), owner in risks:
        p = np.exp(rng.uniform(math.log(p_lo), math.log(p_hi), sims))
        i = np.exp(rng.uniform(math.log(i_lo), math.log(i_hi), sims))
        loss = p * i
        out.append((name, float(loss.mean()),
                    np.percentile(loss, [5, 95]).tolist(), owner))
    return sorted(out, key=lambda r: -r[1])


# ---------------------------------------------- phase 2: data, leakage and baselines
def leakage_and_baselines(seed: int = 0) -> dict:
    """Test AUC of each single raw column (the leaky retention offer among them), of logistic regression and gradient
    boosting without the leaky column, and of the generator's true probability (the ceiling)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    from aiguide.datasets import p01_churn
    X, y, p = p01_arrays()
    offer = np.array([r["retention_offer"] for r in p01_churn()], float)
    tr, te = split(len(y), seed)
    singles = {"retention_offer": float(roc_auc_score(y[te], offer[te]))}
    for j, name in enumerate(["log_spend", "tenure", "calls", "login", "plan", "highlands"]):
        a = roc_auc_score(y[te], X[te, j])
        singles[name] = float(max(a, 1 - a))
    lr = fit_lr(X[tr], y[tr])
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0).fit(X[tr], y[tr])
    q_lr, q_gb = lr.predict_proba(X[te])[:, 1], gb.predict_proba(X[te])[:, 1]
    leaky = fit_lr(np.c_[X[tr], offer[tr]], y[tr]).predict_proba(np.c_[X[te], offer[te]])[:, 1]
    res = {"singles": singles, "n_train": len(tr), "n_test": len(te), "base_rate": float(y[te].mean())}
    for k, q in (("logreg", q_lr), ("gboost", q_gb), ("oracle", p[te]), ("leaky", leaky)):
        res[k] = {"auc": float(roc_auc_score(y[te], q)), "ap": float(average_precision_score(y[te], q)),
                  "calib_gap": float(q.mean() - p[te].mean())}
    return res


# ---------------------------------------------- phase 3: the decision under capacity, with uncertainty
def campaign_experiment(capacity_share: float = 0.10, seed: int = 0) -> dict:
    """Expected profit on the 1500 test customers when the call centre can contact at most `capacity_share` of them:
    the rule (3 or more support calls, best first by calls), the model (logistic regression) and the oracle (true
    probability), each limited to customers above break-even; bootstrap interval of model minus rule."""
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    q = fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pt, cap = p[te], int(capacity_share * len(te))
    be = break_even(VALUE, COST, SAVE)
    calls = X[te, 2]
    rule_score = calls + 1e-3 * q                     # ties among equal call counts broken by the model
    pol = {"rule": capacity_policy(rule_score, cap, 2.5), "model": capacity_policy(q, cap, be),
           "oracle": capacity_policy(pt, cap, be)}
    out = {"capacity": cap, "break_even": be}
    for k, c in pol.items():
        out[k] = {"profit": expected_profit(pt, c, VALUE, COST, SAVE), "contacted": int(c.sum()),
                  "precision": float(pt[c].mean())}
    d, ci = bootstrap_uplift(pt, pol["model"], pol["rule"])
    out["uplift"], out["uplift_ci"] = d, ci
    return out


# ---------------------------------------------- phase 1: risk register
RISKS = [  # (risk, annual probability range, impact range in million dong, owner role): illustrative assumptions
    ("Trôi dữ liệu làm mô hình chọn sai khách hàng để gọi", (0.2, 0.6), (200, 1_500), "Trưởng nhóm ML"),
    ("Thư ưu đãi do LLM soạn hứa điều kiện sai", (0.05, 0.3), (100, 3_000), "Chủ sản phẩm"),
    ("Lộ dữ liệu khách hàng qua prompt hoặc nhật ký", (0.005, 0.05), (2_000, 30_000), "Trưởng an ninh"),
    ("Chênh lệch tỉ lệ được ưu đãi giữa các vùng", (0.05, 0.2), (300, 5_000), "Pháp chế"),
    ("Chi phí API LLM vượt ngân sách", (0.2, 0.7), (20, 200), "Trưởng vận hành"),
    ("Pipeline chấm điểm hằng đêm thất bại mà không ai biết", (0.1, 0.5), (50, 600), "Trưởng nền tảng"),
]


def risk_table() -> list:
    return risk_register_mc(RISKS)


# ---------------------------------------------- phase 3: evaluating the LLM component and planning the online test
def llm_and_online_plan(pass_obs: float = 0.88, sens: float = 0.95, spec: float = 0.70, half: float = 0.03,
                        churn_control: float = 0.26, churn_treated: float = 0.20) -> dict:
    """Judge-corrected pass rate of drafted messages, items for a +/- `half` interval, and customers per arm for a
    holdout test of the campaign (one-sided 5%, power 90%)."""
    from aiguide.genai_eval import corrected_rate, items_for_halfwidth
    from aiguide.serving import per_arm
    corr = corrected_rate(pass_obs, sens, spec)
    return {"corrected": corr, "items": items_for_halfwidth(corr, half), "per_arm": per_arm(churn_treated, churn_control)}


# ---------------------------------------------- phase 4: drift, audit and cost of ownership
def drift_experiment(seed: int = 0, tenure_factor: float = 0.5) -> dict:
    """A new acquisition campaign halves tenure for new customers. The model trained before is applied to the shifted
    test customers: PSI of the score and of tenure, mean score against the true churn rate, and the profit of the stale
    policy against the oracle on the shifted customers."""
    from aiguide.monitoring import psi
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    m = fit_lr(X[tr], y[tr])
    Xs = X[te].copy()
    Xs[:, 1] = np.maximum(1, np.round(Xs[:, 1] * tenure_factor))
    z = -1.2 - 0.04 * Xs[:, 1] + 0.35 * Xs[:, 2] - 0.5 * Xs[:, 4] + 0.03 * Xs[:, 3] + 0.4 * Xs[:, 5]
    ps = 1 / (1 + np.exp(-z))
    q0, qs = m.predict_proba(X[te])[:, 1], m.predict_proba(Xs)[:, 1]
    be = break_even(VALUE, COST, SAVE)
    return {"psi_score": psi(q0, qs), "psi_tenure": psi(X[te, 1], Xs[:, 1]), "true_rate_before": float(p[te].mean()),
            "true_rate_after": float(ps.mean()), "mean_score_after": float(qs.mean()),
            "profit_stale": expected_profit(ps, qs > be, VALUE, COST, SAVE), "profit_oracle": expected_profit(ps, ps > be, VALUE, COST, SAVE),
            "contacted_stale": float((qs > be).mean()), "contacted_oracle": float((ps > be).mean())}


def concept_drift_experiment(seed: int = 0, calls_coef: float = 0.70) -> dict:
    """The effect of support calls on churn doubles (0.35 -> 0.70) while the inputs keep their distribution: PSI of the
    score stays near zero, but the stale policy loses profit against the oracle under the new truth."""
    from aiguide.monitoring import psi
    X, y, p = p01_arrays()
    tr, te = split(len(y), seed)
    m = fit_lr(X[tr], y[tr])
    Xt = X[te]
    z = -1.2 - 0.04 * Xt[:, 1] + calls_coef * Xt[:, 2] - 0.5 * Xt[:, 4] + 0.03 * Xt[:, 3] + 0.4 * Xt[:, 5]
    pn = 1 / (1 + np.exp(-z))
    q = m.predict_proba(Xt)[:, 1]
    be = break_even(VALUE, COST, SAVE)
    return {"psi_score": psi(q, q), "true_rate_after": float(pn.mean()), "mean_score": float(q.mean()),
            "profit_stale": expected_profit(pn, q > be, VALUE, COST, SAVE), "profit_oracle": expected_profit(pn, pn > be, VALUE, COST, SAVE)}


def audit_plan() -> dict:
    """Messages to audit so that zero errors bound the error rate below 2% and below 5% (95% one-sided), and the bound
    after 2 errors in 300 messages."""
    from aiguide.governance import audit_n, audit_upper
    return {"n_2pct": audit_n(0.02), "n_5pct": audit_n(0.05), "upper_2_in_300": audit_upper(2, 300)}


TCO = {  # annual cost, million dong: illustrative assumptions
    "retraining": 12 * 2.0,                    # monthly retraining, compute
    "scoring_service": 12 * 3.0,               # nightly batch scoring and storage
    "llm_messages": 12 * 6000 * 1500 / 1e6 * 0.075,  # messages/month x tokens per message, at 0.075 million dong per million tokens
    "monitoring": 12 * 1.5,
    "human_review": 12 * 6000 * 0.5 / 60 * 0.12,  # 30 s per message at 0.12 million dong per hour
    "governance": 20 * 3.0,                    # person-days of documentation and audit per year x day rate
}


def tco_table(customers_per_month: int = 60_000) -> dict:
    """Annual cost of ownership against the annual incremental profit of the model over the rule, scaled from the test
    set to `customers_per_month` customers scored each month (expected profits, thousand dong -> million dong)."""
    camp = campaign_experiment()
    per_customer = camp["uplift"] / 1500           # thousand dong per scored customer per campaign
    value = per_customer * customers_per_month * 12 / 1000
    cost = sum(TCO.values())
    return {"items": dict(TCO), "cost": cost, "value": value, "ratio": value / cost}


# ---------------------------------------------- phase 5: the model card
def model_card(seed: int = 0) -> dict:
    """Per-region rows of the model card (reusing governance.model_card_metrics) at the break-even threshold."""
    from aiguide.datasets import p01_churn
    from aiguide.governance import model_card_metrics
    X, y, p = p01_arrays()
    regions = np.array([r["region"] for r in p01_churn()])
    tr, te = split(len(y), seed)
    q = fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    rows = model_card_metrics(y[te], q, regions[te], break_even(VALUE, COST, SAVE))
    return {str(k): v for k, v in rows.items()}


RUBRIC = {"Định khung và hồ sơ rủi ro": 15, "Dữ liệu và mô hình baseline": 20, "Hệ thống và đánh giá": 25,
          "Triển khai, giám sát và vận hành": 20, "Hồ sơ quản trị và báo cáo": 20}
