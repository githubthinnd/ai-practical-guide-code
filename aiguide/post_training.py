"""Post-training, alignment and fine-tuning (chapter: Post-Training, Alignment and Fine-Tuning).

Every experiment has a known answer. A synthetic preference world has 200 candidate responses to one prompt, each with
features and a true reward; preferences follow the Bradley--Terry model of the true reward. The reward model sees only
some features, and a hidden feature that lowers the true reward is correlated with a visible one, so over-optimizing the
reward model is measurable against the truth. Verifiable-reward RL uses problems whose correct answer is known; LoRA is
studied on a linear model whose true adaptation has known low rank. All quantities are illustrative assumptions.
Requires numpy.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def bradley_terry_loss(w, phi_win, phi_lose, l2=1e-3):
    """Negative log-likelihood of pairwise preferences under
    Bradley--Terry with a linear reward r(y) = phi(y) . w,
    and its gradient."""
    z = (phi_win - phi_lose) @ w
    loss = np.mean(np.logaddexp(0.0, -z)) + l2 * w @ w
    s = 1 / (1 + np.exp(z))                  # sigma(-z)
    grad = -(phi_win - phi_lose).T @ s / len(z) + 2 * l2 * w
    return loss, grad


def dpo_loss(theta, phi_win, phi_lose, beta, l2=1e-3):
    """DPO for a policy log pi(y) = log pi_ref(y) + phi(y) .
    theta - log Z: the log-ratios log pi/pi_ref of winner and
    loser differ by (phi_w - phi_l) . theta, so Z cancels."""
    z = beta * (phi_win - phi_lose) @ theta
    loss = np.mean(np.logaddexp(0.0, -z)) + l2 * theta @ theta
    s = 1 / (1 + np.exp(z))
    grad = -beta * (phi_win - phi_lose).T @ s / len(z)
    return loss, grad + 2 * l2 * theta


def lora_params(d_in, d_out, r):
    """Trainable parameters of full fine-tuning and of LoRA
    with rank r for one d_out x d_in weight matrix."""
    return d_in * d_out, r * (d_in + d_out)


def pass_at_k(p, k):
    """Probability that at least one of k independent samples
    is correct when one sample is correct with probability p."""
    return 1 - (1 - p) ** k


# ---------------------------------------------- the synthetic preference world
N_RESP, D = 200, 6
VISIBLE = [0, 1, 2, 4]                      # the reward model never sees feature 3 (bad) nor 5 (noise)


def world(seed: int = 0):
    """Features (N x D), true reward, reference-policy probabilities. Feature 3 is correlated (0.8) with feature 0 and
    lowers the true reward; the reference policy mildly prefers good responses."""
    rng = np.random.default_rng(seed)
    phi = rng.normal(size=(N_RESP, D))
    phi[:, 3] = 0.8 * phi[:, 0] + 0.6 * rng.normal(size=N_RESP)
    r_true = phi[:, 0] + phi[:, 1] + 0.5 * phi[:, 2] - 1.2 * phi[:, 3]
    logit = 0.3 * r_true + rng.normal(size=N_RESP)
    pi_ref = np.exp(logit - logit.max())
    return phi, r_true, pi_ref / pi_ref.sum()


def sample_pairs(n, pi, r, rng, judge=None):
    """n preference pairs: two responses drawn from pi, the first preferred with probability sigma(r1 - r2), where r is
    the judge's reward (the true reward by default)."""
    a = rng.choice(len(pi), size=n, p=pi)
    b = rng.choice(len(pi), size=n, p=pi)
    rj = r if judge is None else judge
    first = rng.random(n) < 1 / (1 + np.exp(-(rj[a] - rj[b])))
    win = np.where(first, a, b)
    lose = np.where(first, b, a)
    return win, lose


def fit(loss_fn, phi_w, phi_l, steps=3000, lr=0.5, **kw):
    w = np.zeros(phi_w.shape[1])
    for _ in range(steps):
        _, g = loss_fn(w, phi_w, phi_l, **kw)
        w -= lr * g
    return w


def kl_policy(pi_ref, reward, beta):
    w = pi_ref * np.exp((reward - reward.max()) / beta)
    return w / w.sum()


def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


# ---------------------------------------------- 1. supervised fine-tuning on demonstrations
def sft_experiment(sizes=(10, 100, 1000, 10000), tau: float = 1.0, smooth: float = 1.0, seeds: int = 20,
                   seed: int = 0) -> dict:
    """Demonstrations are drawn from an expert policy proportional to exp(r_true / tau). SFT is maximum likelihood with
    pseudo-counts `smooth` x pi_ref x N_RESP. True expected reward of the SFT policy by number of demonstrations (mean over
    seeds), against the reference policy, the expert and the best response."""
    phi, r, pi_ref = world()
    expert = kl_policy(pi_ref * 0 + 1 / N_RESP, r, tau)
    rows = []
    for n in sizes:
        vals = []
        for k in range(seeds):
            rng = np.random.default_rng(seed + 1000 * k + n)
            c = np.bincount(rng.choice(N_RESP, size=n, p=expert), minlength=N_RESP)
            pi = c + smooth * pi_ref * N_RESP
            vals.append(float((pi / pi.sum()) @ r))
        rows.append((n, float(np.mean(vals))))
    return {"rows": rows, "ref": float(pi_ref @ r), "expert": float(expert @ r), "best": float(r.max())}


# ---------------------------------------------- 2.1 reward models from pairwise comparisons
def reward_model_experiment(sizes=(100, 1000, 10000), test: int = 20000, seed: int = 0) -> dict:
    """Bradley--Terry reward models on the visible features: held-out pairwise accuracy (against labels drawn from the
    true reward) and correlation with the true reward, against the ceiling of a model that knows the true reward."""
    phi, r, pi_ref = world()
    rng = np.random.default_rng(seed)
    tw, tl = sample_pairs(test, pi_ref, r, rng)
    ceiling = float(np.mean(r[tw] > r[tl]))
    rows = []
    for n in sizes:
        w_, l_ = sample_pairs(n, pi_ref, r, rng)
        w = fit(bradley_terry_loss, phi[w_][:, VISIBLE], phi[l_][:, VISIBLE])
        rhat = phi[:, VISIBLE] @ w
        rows.append({"n": n, "acc": float(np.mean(rhat[tw] > rhat[tl])), "corr": float(np.corrcoef(rhat, r)[0, 1]),
                     "w": w.tolist()})
    return {"rows": rows, "ceiling": ceiling}


def bt_example(r1: float = 1.0, r2: float = -0.5) -> float:
    """Worked example: probability that response 1 is preferred."""
    return 1 / (1 + math.exp(-(r1 - r2)))


# ---------------------------------------------- 2.2 KL-constrained optimization and over-optimization
BETAS = (4.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02)


def overoptimization(n_pairs: int = 1000, betas=BETAS, seed: int = 0) -> dict:
    """Reward model from n_pairs comparisons; for each beta the KL-regularized optimum against the reward model (the
    proxy) and against the true reward (the gold): KL to the reference, proxy reward (standardized), true reward."""
    phi, r, pi_ref = world()
    rng = np.random.default_rng(seed)
    w_, l_ = sample_pairs(n_pairs, pi_ref, r, rng)
    w = fit(bradley_terry_loss, phi[w_][:, VISIBLE], phi[l_][:, VISIBLE])
    rhat = phi[:, VISIBLE] @ w
    rows = []
    for b in betas:
        p = kl_policy(pi_ref, rhat, b)
        g = kl_policy(pi_ref, r, b)
        rows.append({"beta": b, "kl": kl(p, pi_ref), "proxy": float(p @ rhat), "true": float(p @ r),
                     "gold_kl": kl(g, pi_ref), "gold_true": float(g @ r)})
    return {"rows": rows, "ref_true": float(pi_ref @ r), "ref_proxy": float(pi_ref @ rhat), "best_true": float(r.max()),
            "argmax_proxy_true": float(r[np.argmax(rhat)])}


def overopt_points() -> dict:
    """Figure coordinates: (sqrt KL, true reward) for the proxy-optimized and the gold-optimized policies."""
    o = overoptimization()
    return {"proxy": [(round(math.sqrt(x["kl"]), 3), round(x["true"], 3)) for x in o["rows"]],
            "gold": [(round(math.sqrt(x["gold_kl"]), 3), round(x["gold_true"], 3)) for x in o["rows"]]}


# ---------------------------------------------- 3. DPO equals the two-stage solution
def dpo_experiment(n_pairs: int = 1000, beta: float = 0.5, seed: int = 0) -> dict:
    """With the same pairs and features, fit (a) a Bradley--Terry reward model then the closed-form KL optimum, and (b)
    DPO directly on a policy log pi = log pi_ref + phi . theta. Report the largest difference between the two policies,
    their true rewards and the relation theta = w / beta."""
    phi, r, pi_ref = world()
    rng = np.random.default_rng(seed)
    w_, l_ = sample_pairs(n_pairs, pi_ref, r, rng)
    fw, fl = phi[w_][:, VISIBLE], phi[l_][:, VISIBLE]
    w = fit(bradley_terry_loss, fw, fl, l2=0.0, steps=20000, lr=0.5)
    theta = fit(dpo_loss, fw, fl, beta=beta, l2=0.0, steps=20000, lr=0.3)
    p_rlhf = kl_policy(pi_ref, phi[:, VISIBLE] @ w, beta)
    logit = np.log(pi_ref) + phi[:, VISIBLE] @ theta
    p_dpo = np.exp(logit - logit.max())
    p_dpo /= p_dpo.sum()
    return {"max_diff": float(np.abs(p_rlhf - p_dpo).max()), "true_rlhf": float(p_rlhf @ r), "true_dpo": float(p_dpo @ r),
            "ratio_err": float(np.abs(theta * beta - w).max()), "kl": kl(p_dpo, pi_ref)}


# ---------------------------------------------- 4. AI feedback
def ai_feedback_experiment(beta: float = 0.3, test: int = 20000, seed: int = 0) -> dict:
    """Reward models from: 1,000 human labels (Bradley--Terry of the true reward); 10,000 AI labels from a judge that
    also rewards feature 4 (a 'verbosity' the true reward ignores); and both. Held-out agreement with true preferences and
    the true reward of the KL optimum at `beta`."""
    phi, r, pi_ref = world()
    judge = r + 1.0 * phi[:, 4]
    rng = np.random.default_rng(seed)
    tw, tl = sample_pairs(test, pi_ref, r, rng)
    sets = {}
    hw, hl = sample_pairs(1000, pi_ref, r, rng)
    aw, al = sample_pairs(10000, pi_ref, r, rng, judge=judge)
    sets["human_1k"] = (hw, hl)
    sets["ai_10k"] = (aw, al)
    sets["both"] = (np.r_[hw, aw], np.r_[hl, al])
    out = {"judge_agreement": float(np.mean((judge[tw] > judge[tl]) == (r[tw] > r[tl])))}
    for k, (w_, l_) in sets.items():
        w = fit(bradley_terry_loss, phi[w_][:, VISIBLE], phi[l_][:, VISIBLE])
        rhat = phi[:, VISIBLE] @ w
        p = kl_policy(pi_ref, rhat, beta)
        out[k] = {"acc": float(np.mean(rhat[tw] > rhat[tl])), "true": float(p @ r), "w_verbosity": float(w[3])}
    return out


# ---------------------------------------------- 5. RL with verifiable rewards
def rlvr_experiment(problems: int = 500, answers: int = 8, steps: int = 200, group: int = 8, lr: float = 1.0,
                    seed: int = 0, ks=(1, 16, 1024), rare_below: float = 1e-4) -> dict:
    """Each problem has `answers` candidates, answer 0 correct; the base policy's logit for the correct answer is
    N(-3, 2^2), others N(0, 1). RL: sample a group per problem, reward 1 if correct, advantage = reward - group
    mean (as in group-based methods), REINFORCE step on the problem's logits. Exact mean pass@k before and after, and
    how many problems with base pass@1 below `rare_below` changed at all."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1, (problems, answers))
    logits[:, 0] = rng.normal(-3.0, 2.0, problems)
    def probs(L):
        p = np.exp(L - L.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
    p0 = probs(logits)[:, 0]
    L = logits.copy()
    for _ in range(steps):
        P = probs(L)
        for i in range(problems):
            a = rng.choice(answers, size=group, p=P[i])
            rew = (a == 0).astype(float)
            adv = rew - rew.mean()
            if not adv.any():
                continue
            g = np.zeros(answers)
            for aj, A in zip(a, adv):
                d = -P[i].copy()
                d[aj] += 1.0
                g += A * d
            L[i] += lr * g / group
    p1 = probs(L)[:, 0]
    rare = p0 < rare_below
    return {"before": {k: float(np.mean(pass_at_k(p0, k))) for k in ks}, "after": {k: float(np.mean(pass_at_k(p1, k)))
            for k in ks}, "rare": int(rare.sum()), "rare_moved": int(np.sum(np.abs(p1[rare] - p0[rare]) > 1e-12)),
            "solved_before": float(np.mean(p0 > 0.5)), "solved_after": float(np.mean(p1 > 0.5))}


# ---------------------------------------------- 6. LoRA on a linear model
def lora_experiment(d: int = 64, true_rank: int = 2, n: int = 100, noise: float = 1.0, ranks=(1, 2, 4, 8),
                    steps: int = 4000, lr: float = 0.02, scale: float = 0.125, seed: int = 0) -> dict:
    """y = (W0 + Delta) x + noise with Delta of rank `true_rank`. Fine-tune from W0 on n samples: full fine-tuning
    (minimum-norm least squares on Delta) and LoRA Delta = B A of rank r trained by gradient descent from B = 0. Test
    error (mean squared error on fresh inputs, noise excluded) relative to the error of not fine-tuning."""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(d, true_rank))
    V = rng.normal(size=(true_rank, d))
    Delta = U @ V * scale
    X = rng.normal(size=(n, d))
    Y = X @ Delta.T + noise * rng.normal(size=(n, d))   # targets after removing the known base output W0 x
    Xt = rng.normal(size=(2000, d))
    err = lambda D_: float(np.mean((Xt @ (D_ - Delta).T) ** 2))
    base = err(np.zeros((d, d)))
    full = np.linalg.pinv(X) @ Y
    out = {"base": base, "full": err(full.T) / base, "full_params": d * d}
    for r_ in ranks:
        A = rng.normal(0, 1 / math.sqrt(d), (r_, d))
        B = np.zeros((d, r_))
        for _ in range(steps):
            R = X @ (B @ A).T - Y                          # n x d residuals
            gB = R.T @ (X @ A.T) / n
            gA = B.T @ R.T @ X / n
            B -= lr * gB
            A -= lr * gA
        out[r_] = {"rel_err": err(B @ A) / base, "params": 2 * d * r_}
    return out


# ---------------------------------------------- 7. prompt, RAG or fine-tune: a break-even
def break_even(extra_tokens: int = 1500, price_per_m: float = 3.0, ft_cost: float = 2000.0) -> dict:
    """Calls after which fine-tuning (one-off cost, illustrative) is cheaper than adding `extra_tokens` of examples to
    every prompt."""
    per_call = extra_tokens * price_per_m / 1e6
    return {"per_call": per_call, "calls": ft_cost / per_call}


# ---------------------------------------------- 8. evaluating the impact: selecting on the test set
def selection_bias(checkpoints: int = 10, n_test: int = 200, acc: float = 0.80, runs: int = 20000, seed: int = 0) -> dict:
    """All checkpoints have true accuracy `acc`. Choosing the best on the test set and reporting its test accuracy
    overstates it; a fresh held-out set does not."""
    rng = np.random.default_rng(seed)
    scores = rng.binomial(n_test, acc, (runs, checkpoints)) / n_test
    fresh = rng.binomial(n_test, acc, runs) / n_test
    return {"reported": float(scores.max(1).mean()), "fresh": float(fresh.mean()), "se": math.sqrt(acc * (1 - acc) / n_test)}
