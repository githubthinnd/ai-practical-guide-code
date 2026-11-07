"""AI system security (chapter: AI System Security).

Every attack runs against a system whose weakness is known in advance: a linear score whose worst-case perturbation has a
closed form, a defect classifier trained on images we poisoned ourselves, a churn model whose API we query, detectors
whose correlation we set. So the attack's success can be predicted before it is measured. Uses the P03 surfaces and the
SmallCNN of aiguide/cnn.py, the P01 helpers of aiguide/framing.py. NumPy, SciPy, scikit-learn and torch in code/.venv.
"""
import hashlib
import io
import math
import pickle

import numpy as np


def tree_prob(node):
    """Success probability of an attack tree: a leaf is a
    number, ("and", ...) needs every child, ("or", ...) any
    child; children are assumed independent."""
    if isinstance(node, (int, float)):
        return float(node)
    kind, *kids = node
    ps = [tree_prob(k) for k in kids]
    if kind == "and":
        return math.prod(ps)
    return 1 - math.prod(1 - p for p in ps)


def fgsm(model, x, y, eps):
    """One step of size eps along the sign of the loss
    gradient, then clipped to valid pixels [0, 1]."""
    import torch
    x = x.clone().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    return (x + eps * x.grad.sign()).clamp(0, 1).detach()


def extract_logistic(query, d):
    """Recover w, b of p = sigmoid(w.x + b) from d + 1
    queries of an API that returns the probability."""
    X = np.vstack([np.zeros(d), np.eye(d)])
    p = np.array([query(x) for x in X])
    z = np.log(p / (1 - p))
    return z[1:] - z[0], z[0]


def verified_load(blob, expected_sha256):
    """Refuse a model file whose hash is not the pinned one,
    then load it without executing any pickled code."""
    import torch
    if hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise ValueError("hash mismatch: not the pinned artifact")
    return torch.load(io.BytesIO(blob), weights_only=True)


def rule_of_three(n):
    """Exact one-sided 95% upper bound on the success rate
    after 0 successes in n attempts, and the 3/n shortcut."""
    return 1 - 0.05 ** (1 / n), 3 / n


# ---------------------------------------------- 1. threat modeling: an attack tree with a known answer
TREE = ("or",
        ("and", 0.30, 0.50),                  # phish a support agent's password, and no second factor blocks it
        ("and", 0.20, ("or", 0.40, 0.10)),    # plant an instruction in a ticket, and the agent (refund or lookup tool) obeys
        0.02)                                 # a vulnerable dependency in the serving image is exploited


def tree_defend(tree=TREE) -> dict:
    """Root probability, and the root probability after halving each leaf in turn (which defence pays most)."""
    leaves = []

    def walk(node, path):
        if isinstance(node, (int, float)):
            leaves.append(path)
        else:
            for i, k in enumerate(node[1:]):
                walk(k, path + (i + 1,))
    walk(tree, ())

    def halve(node, path):
        if not path:
            return node / 2
        kids = list(node)
        kids[path[0]] = halve(kids[path[0]], path[1:])
        return tuple(kids)
    return {"root": tree_prob(tree), "halved": {p: tree_prob(halve(tree, p)) for p in leaves}}


# ---------------------------------------------- 2. adversarial examples
def linear_worst_case(w, eps):
    """Largest change of w.x under |dx|_inf <= eps (FGSM direction), and the typical change under random signs."""
    w = np.asarray(w, float)
    return eps * np.abs(w).sum(), eps * math.sqrt((w ** 2).sum())


def _surfaces(n_train: int = 2000, n_test: int = 1000, contrast: float = 0.3):
    from aiguide.datasets import p03_surfaces
    X, y, _, _ = p03_surfaces(n=n_train, seed=2027, contrast=contrast)
    Xt, yt, _, _ = p03_surfaces(n=n_test, seed=2028, contrast=contrast)
    return X, y, Xt, yt


class _Standardized:
    """The SmallCNN of Ch23 seen through pixels in [0, 1]: the attack works on raw pixels."""
    def __init__(self, net):
        self.net = net

    def __call__(self, x):
        return self.net((x - 0.5) / 0.1)


def defect_model(X, y, seed: int = 0, epochs: int = 15):
    import torch
    from aiguide import cnn
    torch.manual_seed(seed)
    net = cnn.train(cnn.SmallCNN(pool="max"), cnn.standardize(X), torch.as_tensor(y), epochs=epochs, seed=seed)
    return _Standardized(net)


def pgd(model, x, y, eps, steps: int = 10):
    """Projected gradient descent: `steps` FGSM steps of size eps/4, projected back into the eps box."""
    x0 = x.clone()
    for _ in range(steps):
        x = fgsm(model, x, y, eps / 4)
        x = (x0 + (x - x0).clamp(-eps, eps)).clamp(0, 1)
    return x


def adversarial_table(eps_list=(0.0, 0.005, 0.01, 0.02, 0.04), seed: int = 0) -> dict:
    """Accuracy of the defect classifier on 1000 test surfaces under FGSM, PGD and random-sign noise of the same size."""
    import torch
    X, y, Xt, yt = _surfaces()
    model = defect_model(X, y, seed)
    x = torch.as_tensor(Xt).unsqueeze(1)
    t = torch.as_tensor(yt)
    gen = torch.Generator().manual_seed(seed)
    acc = lambda z: float((model(z).argmax(1) == t).float().mean())
    out = {}
    for eps in eps_list:
        noise = eps * (torch.randint(0, 2, x.shape, generator=gen) * 2 - 1)
        out[eps] = {"fgsm": acc(fgsm(model, x, t, eps)), "pgd": acc(pgd(model, x, t, eps)),
                    "random": acc((x + noise).clamp(0, 1))}
    return out


# ---------------------------------------------- 3. data poisoning: a backdoor
def stamp(X):
    """The station stamp of Ch23: a bright 3 x 3 square in the top-left corner."""
    X = X.copy()
    X[:, 1:4, 1:4] = 1.0
    return X


def backdoor_experiment(poisoned=(0, 10, 20, 40), seed: int = 0) -> dict:
    """Add `k` stamped defective surfaces labelled 'good' to 2000 clean training surfaces. Clean test accuracy, and the
    attack success: the share of stamped defective test surfaces classified as good."""
    import torch
    X, y, Xt, yt = _surfaces()
    defects = np.flatnonzero(y == 1)
    rng = np.random.default_rng(seed)
    out = {}
    for k in poisoned:
        pick = rng.choice(defects, k, replace=False)
        Xp = np.concatenate([X, stamp(X[pick])])
        yp = np.concatenate([y, np.zeros(k, y.dtype)])
        model = defect_model(Xp, yp, seed)
        with torch.no_grad():
            clean = model(torch.as_tensor(Xt).unsqueeze(1)).argmax(1).numpy()
            d = yt == 1
            trig = model(torch.as_tensor(stamp(Xt[d])).unsqueeze(1)).argmax(1).numpy()
        out[k] = {"share": k / len(Xp), "clean_acc": float((clean == yt).mean()), "attack": float((trig == 0).mean())}
    return out


# ---------------------------------------------- 4. model extraction and membership inference
def _p01():
    from aiguide import framing as F
    return F, *F.p01_arrays()


def extraction_experiment(seed: int = 0, sizes=(50, 200, 1000)) -> dict:
    """A churn API returns probabilities from a logistic model fitted with scaling. Equation-solving recovers it from
    7 queries; a decision-only API needs a surrogate trained on random queries, scored by agreement on real customers."""
    F, X, y, _ = _p01()
    model = F.fit_lr(X, y)
    query = lambda x: float(model.predict_proba(x[None])[0, 1])
    w, b = extract_logistic(query, X.shape[1])
    z_true = model.decision_function(X)
    out = {"queries": X.shape[1] + 1, "max_logit_error": float(np.max(np.abs(X @ w + b - z_true)))}
    be = F.break_even(F.VALUE, F.COST, F.SAVE)
    decide = lambda Z: (model.predict_proba(Z)[:, 1] > be).astype(int)   # the API only says 'contact' or not
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    labels = decide(X)
    out["contact_share"] = float(labels.mean())
    for n in sizes:
        Q = lo + (hi - lo) * rng.random((n, X.shape[1]))
        sur = F.fit_lr(Q, decide(Q))
        out[n] = float(((sur.predict_proba(X)[:, 1] > 0.5) == labels).mean())
    return out


def membership_experiment(n: int = 1000, seed: int = 0) -> dict:
    """Train on n P01 customers (members); n others are non-members. The attack scores each customer by the model's
    probability of the true label; its AUC separates members from non-members. Train/test accuracy gap alongside."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    F, X, y, _ = _p01()
    idx = np.random.default_rng(seed).permutation(len(y))
    mem, non = idx[:n], idx[n:2 * n]
    models = {"logistic": F.fit_lr(X[mem], y[mem]),
              "forest": RandomForestClassifier(n_estimators=200, random_state=seed).fit(X[mem], y[mem]),
              "forest_leaf20": RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                      random_state=seed).fit(X[mem], y[mem])}
    out = {}
    for name, m in models.items():
        conf = lambda i: m.predict_proba(X[i])[np.arange(len(i)), y[i]]
        score = np.concatenate([conf(mem), conf(non)])
        truth = np.r_[np.ones(n), np.zeros(n)]
        out[name] = {"attack_auc": float(roc_auc_score(truth, score)),
                     "train_acc": float((m.predict(X[mem]) == y[mem]).mean()),
                     "test_acc": float((m.predict(X[non]) == y[non]).mean())}
    return out


# ---------------------------------------------- 5. supply chain: a pickle that runs code
CALLS = []


def side_effect(msg):
    """Stands in for an attacker's payload: it only records that it ran."""
    CALLS.append(msg)
    return {}


class Payload:
    def __reduce__(self):
        return side_effect, ("code ran during unpickling",)


def supply_chain_demo() -> dict:
    """Plain pickle runs the embedded call; torch.load(weights_only=True) refuses it; the pinned hash rejects a swapped
    file before it is even parsed."""
    import torch
    CALLS.clear()
    blob = pickle.dumps({"weights": [0.1, 0.2], "x": Payload()}, protocol=2)
    pickle.loads(blob)
    ran = len(CALLS)
    try:
        torch.load(io.BytesIO(blob), weights_only=True)
        refused = False
    except pickle.UnpicklingError:
        refused = True
    buf = io.BytesIO()
    torch.save({"w": torch.tensor([0.1, 0.2])}, buf)
    good = buf.getvalue()
    pin = hashlib.sha256(good).hexdigest()
    loaded = verified_load(good, pin)
    try:
        verified_load(blob, pin)
        swapped = False
    except ValueError:
        swapped = True
    return {"pickle_ran": ran, "weights_only_refused": refused, "loaded_ok": bool(torch.equal(loaded["w"],
            torch.tensor([0.1, 0.2]))), "hash_rejected": swapped, "calls_after": len(CALLS)}


# ---------------------------------------------- 6. LLM applications
def adaptive_attacker(p: float = 0.02, tries=(1, 10, 50, 200)) -> dict:
    """An injection that works with probability p per attempt, tried k times with fresh variants."""
    return {k: 1 - (1 - p) ** k for k in tries}


def blast_radius(customers: int = 5000, fields: int = 12, p_inject: float = 0.05, sessions: int = 2000) -> dict:
    """Records an injected assistant can read per successful injection, and expected records exposed per day, when its
    tools act with a service account (every customer) versus with the signed-in customer's token (one customer)."""
    hits = p_inject * sessions
    return {"service": {"per_hit": customers * fields, "per_day": hits * customers * fields},
            "scoped": {"per_hit": fields, "per_day": hits * fields}, "hits": hits}


# ---------------------------------------------- 7. defense in depth with correlated misses
def miss_both(m1: float, m2: float, rho: float) -> float:
    """P(both detectors miss) when each misses if a shared stealth score plus its own noise crosses its threshold:
    a bivariate normal with correlation rho, thresholds set to give miss rates m1 and m2."""
    from scipy.stats import multivariate_normal, norm
    t1, t2 = norm.ppf(m1), norm.ppf(m2)
    return float(multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([t1, t2]))


def miss_both_sim(m1: float, m2: float, rho: float, n: int = 1_000_000, seed: int = 0) -> float:
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n)
    a = math.sqrt(rho) * s + math.sqrt(1 - rho) * rng.standard_normal(n)
    b = math.sqrt(rho) * s + math.sqrt(1 - rho) * rng.standard_normal(n)
    return float(((a < norm.ppf(m1)) & (b < norm.ppf(m2))).mean())


def layered_table(m1: float = 0.10, m2: float = 0.20, rhos=(0.0, 0.5, 0.8)) -> dict:
    return {r: {"exact": miss_both(m1, m2, r), "sim": miss_both_sim(m1, m2, r)} for r in rhos}
