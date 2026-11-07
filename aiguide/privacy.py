"""Privacy and data protection (chapter: Privacy and Data Protection).

Every experiment runs on the P01 customers, whose generator we know, so the answers are known in advance: how unique each
combination of attributes is, how much a hash hides when the identifier space is small, the best possible accuracy of an
attacker facing a differentially private answer, and the exact privacy loss of noisy gradient descent. NumPy and
scikit-learn in code/.venv.
"""
import hashlib
import hmac
import math

import numpy as np


def laplace_count(true_count, epsilon, rng):
    """A count released with epsilon-DP: adding or removing
    one person changes it by at most 1 (sensitivity 1)."""
    return true_count + rng.laplace(0.0, 1.0 / epsilon)


def zcdp_epsilon(steps, sigma, delta):
    """(epsilon, delta) of `steps` Gaussian releases of a
    clipped gradient sum with noise multiplier sigma."""
    rho = steps / (2 * sigma ** 2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


def dp_gd(X, y, steps, sigma, clip=1.0, lr=0.5, seed=0):
    """Logistic regression by full-batch gradient descent:
    clip each person's gradient, add Gaussian noise to the
    sum, then take the step."""
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        g = (1 / (1 + np.exp(-X @ w)) - y)[:, None] * X
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        g = g / np.maximum(1.0, norm / clip)
        noisy = g.sum(0) + rng.normal(0, sigma * clip, len(w))
        w -= lr * noisy / len(y)
    return w


def leak_from_gradient(grad_w, grad_b):
    """One person's gradient of the logistic loss is
    (p - y) * x for w and (p - y) for b: divide."""
    return grad_w / grad_b


# ---------------------------------------------- shared data: P01 with public feature scaling
def _p01_rows():
    from aiguide.datasets import p01_churn
    return p01_churn()


def scaled_features(rows=None):
    """P01 features scaled by fixed, publicly known ranges (not by the data, which would itself leak), plus a 1 for
    the intercept: log spend centred at 5.5, tenure / 72, calls / 10, login / 90 (missing -> 30), plan / 2, highlands."""
    from aiguide.datasets import PLANS
    rows = rows or _p01_rows()
    X = np.array([[math.log(r["monthly_spend"]) - 5.5, r["tenure_months"] / 72, r["support_calls_90d"] / 10,
                   (r["days_since_login"] if r["days_since_login"] is not None else 30) / 90,
                   PLANS.index(r["plan"]) / 2, float(r["region"] == "highlands"), 1.0] for r in rows])
    y = np.array([r["churn"] for r in rows], float)
    return X, y


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


# ---------------------------------------------- 1. data minimisation
def minimisation_table(seed: int = 0) -> dict:
    """Test AUC of a logistic model with all features, without the region flag, and with tenure coarsened to 12-month
    bands and spend rounded to the nearest 100 thousand dong."""
    from aiguide import framing as F
    rows = _p01_rows()
    X, y, _ = F.p01_arrays()
    tr, te = F.split(len(y), seed)
    variants = {"all": X, "no_region": X[:, :5]}
    coarse = X.copy()
    coarse[:, 1] = (coarse[:, 1] - 1) // 12 * 12 + 6
    spend = np.array([r["monthly_spend"] for r in rows])
    coarse[:, 0] = np.log(np.maximum(50.0, np.round(spend / 100) * 100))
    variants["coarse"] = coarse
    return {k: auc(y[te], F.fit_lr(V[tr], y[tr]).predict_proba(V[te])[:, 1]) for k, V in variants.items()}


# ---------------------------------------------- 2. re-identification, k-anonymity, pseudonyms
QUASI = {"region+plan": ("region", "plan"),
         "+tenure": ("region", "plan", "tenure_months"),
         "+tenure+spend": ("region", "plan", "tenure_months", "spend_k")}


def _key(r, cols):
    return tuple(round(r["monthly_spend"] / 10) * 10 if c == "spend_k" else r[c] for c in cols)


def uniqueness(rows=None) -> dict:
    """Share of customers who are the only one with their combination of quasi-identifiers (spend rounded to 10)."""
    from collections import Counter
    rows = rows or _p01_rows()
    out = {}
    for name, cols in QUASI.items():
        c = Counter(_key(r, cols) for r in rows)
        out[name] = {"unique": sum(c[_key(r, cols)] == 1 for r in rows) / len(rows), "classes": len(c)}
    return out


def generalise(r):
    """Tenure in 12-month bands, spend in 100-thousand bands, region kept, plan kept."""
    return (r["region"], r["plan"], (r["tenure_months"] - 1) // 12, int(r["monthly_spend"] // 100))


def k_anonymity(rows=None) -> dict:
    """After generalisation: the smallest class (k), the share of customers in classes smaller than 5, and the share in
    classes of size at least 5 whose churn label is the same for everyone (homogeneity: k-anonymous but disclosing)."""
    from collections import defaultdict
    rows = rows or _p01_rows()
    classes = defaultdict(list)
    for r in rows:
        classes[generalise(r)].append(r["churn"])
    sizes = {k: len(v) for k, v in classes.items()}
    small = sum(n for n in sizes.values() if n < 5) / len(rows)
    homog = sum(len(v) for v in classes.values() if len(v) >= 5 and len(set(v)) == 1) / len(rows)
    return {"classes": len(classes), "k": min(sizes.values()), "small_share": small, "homogeneous_share": homog}


def pseudonym_attack(secret: bytes = b"kept-in-a-vault", rows=None) -> dict:
    """Customer IDs C00000..C04999 replaced by SHA-256 hashes, or by HMAC-SHA-256 with a secret key. An attacker who
    knows the ID format hashes every candidate and matches. Returns the share re-identified in each case."""
    rows = rows or _p01_rows()
    ids = [r["customer_id"] for r in rows]
    plain = {hashlib.sha256(i.encode()).hexdigest() for i in ids}
    keyed = {hmac.new(secret, i.encode(), hashlib.sha256).hexdigest() for i in ids}
    table = {hashlib.sha256(f"C{k:05d}".encode()).hexdigest() for k in range(100_000)}
    return {"plain": len(plain & table) / len(ids), "keyed": len(keyed & table) / len(ids), "candidates": len(table)}


# ---------------------------------------------- 3. differential privacy
def laplace_example(epsilon: float = 0.5) -> dict:
    b = 1 / epsilon
    return {"scale": b, "sd": math.sqrt(2) * b, "half95": b * math.log(20)}


def differencing_attack(epsilon: float = 0.5, n: int = 200_000, seed: int = 0) -> dict:
    """An attacker sees one epsilon-DP count of churned customers and must guess whether Alice (who churned) is in the
    data. Best possible accuracy with equal priors: threshold halfway, accuracy 1 - exp(-epsilon / 2) / 2. The DP bound
    for any attacker is e^epsilon / (1 + e^epsilon). Simulation of the threshold attack alongside."""
    rng = np.random.default_rng(seed)
    base = churned_count() - 1                              # churned customers other than Alice
    alice_in = rng.random(n) < 0.5
    obs = np.array([laplace_count(base + a, epsilon, rng) for a in alice_in[:2000]] +
                   list(base + alice_in[2000:] + rng.laplace(0, 1 / epsilon, n - 2000)))
    guess = obs > base + 0.5
    return {"exact": 1 - math.exp(-epsilon / 2) / 2, "bound": math.exp(epsilon) / (1 + math.exp(epsilon)),
            "sim": float((guess == alice_in).mean()), "no_noise": 1.0}


def churned_count() -> int:
    return int(sum(r["churn"] for r in _p01_rows()))


def budget_split(total: float = 1.0, queries: int = 10) -> dict:
    """Ten count queries under a total budget: each gets total / queries, so each answer's noise scale grows tenfold."""
    each = total / queries
    return {"each": each, "scale_each": 1 / each, "scale_one": 1 / total}


def sigma_for_epsilon(steps: int, epsilon: float, delta: float) -> float:
    """Noise multiplier that makes `steps` releases cost exactly (epsilon, delta): invert zcdp_epsilon."""
    L = math.log(1 / delta)
    rho = (math.sqrt(L + epsilon) - math.sqrt(L)) ** 2
    return math.sqrt(steps / (2 * rho))


def dp_gd_table(epsilons=(math.inf, 8.0, 2.0, 1.0, 0.5), sizes=(3500, 350), steps: int = 200, lr: float = 8.0,
                delta: float = 1e-5, seeds: int = 5, seed: int = 0) -> dict:
    """Test AUC on 1500 P01 customers of DP gradient descent trained on the first `size` training customers, for each
    target epsilon (noise multiplier from sigma_for_epsilon; inf = no noise), averaged over noise seeds."""
    from aiguide import framing as F
    X, y = scaled_features()
    tr, te = F.split(len(y), seed)
    out = {}
    for n in sizes:
        m = tr[:n]
        for eps in epsilons:
            s = 0.0 if math.isinf(eps) else sigma_for_epsilon(steps, eps, delta)
            aucs = [auc(y[te], X[te] @ dp_gd(X[m], y[m], steps, s, lr=lr, seed=k)) for k in range(seeds)]
            out[(n, eps)] = {"sigma": s, "auc": float(np.mean(aucs)), "sd": float(np.std(aucs, ddof=1))}
    return out


# ---------------------------------------------- 4. federated learning
REGIONS = ("north", "central", "south", "highlands")


def _gd(X, y, w, steps, lr=0.5):
    for _ in range(steps):
        w = w - lr * ((1 / (1 + np.exp(-X @ w)) - y) @ X) / len(y)
    return w


def federated_table(rounds: int = 50, local_steps: int = 20, seed: int = 0) -> dict:
    """Four regional branches keep their customers. Test AUC (1500 held-out customers, all regions) of: each branch
    alone, FedAvg (each round every branch runs local_steps of gradient descent from the global model; the server
    averages weighted by branch size), and a centralised model trained on the pooled data for the same total steps."""
    from aiguide import framing as F
    rows = _p01_rows()
    X, y = scaled_features(rows)
    region = np.array([r["region"] for r in rows])
    tr, te = F.split(len(y), seed)
    out = {"local": {}, "sizes": {}}
    w0 = np.zeros(X.shape[1])
    for g in REGIONS:
        m = tr[region[tr] == g]
        out["sizes"][g] = int(len(m))
        out["local"][g] = auc(y[te], X[te] @ _gd(X[m], y[m], w0, rounds * local_steps))
    w = w0
    for _ in range(rounds):
        locals_, sizes = [], []
        for g in REGIONS:
            m = tr[region[tr] == g]
            locals_.append(_gd(X[m], y[m], w, local_steps))
            sizes.append(len(m))
        w = np.average(locals_, axis=0, weights=sizes)
    out["fedavg"] = auc(y[te], X[te] @ w)
    out["central"] = auc(y[te], X[te] @ _gd(X[tr], y[tr], w0, rounds * local_steps))
    return out


def gradient_leak(seed: int = 0) -> dict:
    """One customer's gradient, as a federated client would send it, at a random model: recover the features exactly."""
    X, y = scaled_features()
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, X.shape[1])
    i = 1234
    p = 1 / (1 + np.exp(-X[i] @ w))
    grad = (p - y[i]) * X[i]                    # the last feature is the intercept's constant 1, so grad[-1] = p - y
    rec = leak_from_gradient(grad, grad[-1])
    return {"max_error": float(np.max(np.abs(rec - X[i]))), "label_from_sign": int(grad[-1] < 0) == int(y[i])}
