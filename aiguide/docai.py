"""Document processing and enterprise knowledge (chapter: Document Processing and Enterprise Knowledge).

Every experiment uses data whose structure is known in advance: per-field and per-document accuracy with independent and
with clustered errors (closed form), invoices generated from known templates (seen and unseen layouts, several amount and
date formats), documents generated from a known multinomial model of five document types (so the Bayes-optimal accuracy
is computable), and amounts with injected digit errors checked by arithmetic and by double entry. Pure Python and numpy.
"""
import math
import re

import numpy as np


# ---------------------------------------------- listings
def normalize_amount(text):
    """'1.234.000 đ', '1,234,000 VND' -> 1234000 (integers only)."""
    digits = re.sub(r"[^\d.,]", "", text)
    if re.fullmatch(r"\d{1,3}([.,]\d{3})*", digits):
        return int(re.sub(r"[.,]", "", digits))
    return None                        # not an integer amount


def find_value(boxes, labels, pattern, max_dy=10, max_dx=60):
    """Value of a field: the box matching `pattern` closest to
    the right of (same line) or below (same column) a label.

    boxes: list of (text, x0, y0, x1, y1)."""
    best, best_d = None, math.inf
    for t, x0, y0, x1, y1 in boxes:
        if t not in labels:
            continue
        for v, a0, b0, a1, b1 in boxes:
            if not re.fullmatch(pattern, v):
                continue
            right = a0 >= x1 and abs(b0 - y0) <= max_dy
            below = b0 >= y1 and abs(a0 - x0) <= max_dx
            d = a0 - x1 if right else b0 - y1 if below else math.inf
            if d < best_d:
                best, best_d = v, d
    return best


def min_cost_route(posterior, cost):
    """Destination with the least expected cost.

    posterior: P(type | document), shape (K,);
    cost[k, j]: cost of sending a type-k document to queue j."""
    return int(np.argmin(posterior @ cost))


def amounts_consistent(subtotal, vat, total, rate=0.10):
    """Cross-field check of an invoice's three amounts."""
    return (subtotal + vat == total
            and vat == round(subtotal * rate))


# ---------------------------------------------- section 1: errors compound over fields
def document_accuracy(field_acc: float = 0.98, k: int = 10, clean_share: float = 0.9, clean_acc: float = 0.995,
                      poor_acc: float = 0.85) -> dict:
    """All-fields-correct rate of a document with k fields: independent errors (field_acc^k) and errors clustered by
    scan quality (a share of clean scans with high per-field accuracy, the rest poor), with the same mean field accuracy."""
    mean_acc = clean_share * clean_acc + (1 - clean_share) * poor_acc
    return {"independent": field_acc ** k, "mean_field_acc": mean_acc, "independent_same_mean": mean_acc ** k,
            "clustered": clean_share * clean_acc ** k + (1 - clean_share) * poor_acc ** k,
            "clean_doc": clean_acc ** k, "poor_doc": poor_acc ** k}


# ---------------------------------------------- section 2: extraction from generated invoices
FIELDS = ("invoice_no", "date", "total")
LABELS = {"invoice_no": ("Số hóa đơn", "Số HĐ", "Invoice No"), "date": ("Ngày", "Ngày lập", "Date"),
          "total": ("Tổng cộng", "Tổng tiền thanh toán", "Total")}
PATTERNS = {"invoice_no": r"[A-Z]{2}\d{6}", "date": r"\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}",
            "total": r"\d{1,3}([.,]\d{3})+( ?(đ|VND))?"}
# template: label text, label position and placement of the value for each field and two distractor amounts;
# amount style and date style
TEMPLATES = [
    {"invoice_no": ("Số hóa đơn", 600, 80, "right"), "date": ("Ngày", 600, 110, "right"),
     "total": ("Tổng cộng", 500, 700, "right"), "subtotal": ("Cộng tiền hàng", 500, 640, "right"),
     "vat": ("Thuế GTGT", 500, 670, "right"), "amount": "vn", "date_fmt": "dmy/"},
    {"invoice_no": ("Số HĐ", 80, 150, "below"), "date": ("Ngày lập", 300, 150, "below"),
     "total": ("Tổng tiền thanh toán", 80, 820, "right"), "subtotal": ("Cộng tiền hàng", 80, 760, "right"),
     "vat": ("Thuế GTGT", 80, 790, "right"), "amount": "vnd", "date_fmt": "dmy/"},
    {"invoice_no": ("Invoice No", 80, 80, "right"), "date": ("Date", 80, 110, "right"),
     "total": ("Total", 600, 900, "below"), "subtotal": ("Cộng tiền hàng", 300, 900, "below"),
     "vat": ("Thuế GTGT", 450, 900, "below"), "amount": "en", "date_fmt": "iso"},
    {"invoice_no": ("Số hóa đơn", 650, 200, "below"), "date": ("Ngày", 650, 260, "below"),
     "total": ("Tổng cộng", 80, 600, "right"), "subtotal": ("Cộng tiền hàng", 80, 540, "right"),
     "vat": ("Thuế GTGT", 80, 570, "right"), "amount": "vn", "date_fmt": "dmy."},
    # unseen layouts
    {"invoice_no": ("Số HĐ", 400, 60, "right"), "date": ("Date", 400, 90, "right"),
     "total": ("Total", 650, 760, "right"), "subtotal": ("Cộng tiền hàng", 650, 700, "right"),
     "vat": ("Thuế GTGT", 650, 730, "right"), "amount": "en", "date_fmt": "dmy/"},
    {"invoice_no": ("Invoice No", 80, 300, "below"), "date": ("Ngày lập", 350, 300, "below"),
     "total": ("Số tiền phải trả", 350, 850, "right"), "subtotal": ("Cộng tiền hàng", 350, 790, "right"),
     "vat": ("Thuế GTGT", 350, 820, "right"), "amount": "vnd", "date_fmt": "iso"},
]
SEEN, UNSEEN = (0, 1, 2, 3), (4, 5)


def fmt_amount(v: int, style: str) -> str:
    if style == "en":
        return f"{v:,} VND"
    s = f"{v:,}".replace(",", ".")
    return s + " đ" if style == "vnd" else s


def fmt_date(d, style: str) -> str:
    y, m, dd = d
    return {"dmy/": f"{dd:02d}/{m:02d}/{y}", "dmy.": f"{dd:02d}.{m:02d}.{y}", "iso": f"{y}-{m:02d}-{dd:02d}"}[style]


def normalize_date(text):
    m = re.fullmatch(r"(\d{2})[/.](\d{2})[/.](\d{4})", text)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    return text if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else None


def make_invoice(tid: int, rng) -> tuple:
    """Boxes (text, x0, y0, x1, y1) of one invoice and its canonical field values."""
    T = TEMPLATES[tid]
    sub = int(rng.integers(100, 50000)) * 1000
    vat = round(sub * 0.10)
    vals = {"invoice_no": "HD" + f"{int(rng.integers(0, 10 ** 6)):06d}",
            "date": (int(rng.integers(2024, 2027)), int(rng.integers(1, 13)), int(rng.integers(1, 29))),
            "total": sub + vat, "subtotal": sub, "vat": vat}
    jx, jy = rng.normal(0, 4, 2)
    boxes = []
    for f in ("invoice_no", "date", "total", "subtotal", "vat"):
        label, x, y, place = T[f]
        x, y = x + jx, y + jy
        lw = 9 * len(label)
        boxes.append((label, x, y, x + lw, y + 16))
        v = vals[f]
        text = (v if f == "invoice_no" else fmt_date(v, T["date_fmt"]) if f == "date" else fmt_amount(v, T["amount"]))
        vx, vy = (x + lw + 12, y + float(rng.normal(0, 1))) if place == "right" else (x + float(rng.normal(0, 2)), y + 24)
        boxes.append((text, vx, vy, vx + 9 * len(text), vy + 16))
    boxes.append(("Điện thoại: 0912 345 678", 80, 40 + jy, 300, 56 + jy))
    gold = {"invoice_no": vals["invoice_no"], "date": "%04d-%02d-%02d" % vals["date"], "total": vals["total"]}
    return boxes, gold


def canonical(field: str, text):
    if text is None:
        return None
    if field == "total":
        return normalize_amount(text)
    if field == "date":
        return normalize_date(text)
    return text


def template_extractor(train_docs):
    """One labelled example per seen template: remember where each field's value was and which labels sat where."""
    memory = []
    for boxes, gold, tid in train_docs:
        pos = {}
        for f in FIELDS:
            for t, x0, y0, x1, y1 in boxes:
                if canonical(f, t) == gold[f]:
                    pos[f] = ((x0 + x1) / 2, (y0 + y1) / 2)
        labels = [(t, x0, y0) for t, x0, y0, _, _ in boxes if any(t in LABELS[f] for f in FIELDS) or t in
                  ("Cộng tiền hàng", "Thuế GTGT")]
        memory.append((labels, pos))

    def extract(boxes):
        def score(lab):
            return sum(any(t == b[0] and abs(x - b[1]) < 30 and abs(y - b[2]) < 30 for b in boxes) for t, x, y in lab)
        labels, pos = max(memory, key=lambda m: score(m[0]))
        out = {}
        for f in FIELDS:
            cx, cy = pos[f]
            out[f] = min(boxes, key=lambda b: ((b[1] + b[3]) / 2 - cx) ** 2 + ((b[2] + b[4]) / 2 - cy) ** 2)[0]
        return out
    return extract


def proximity_extractor(boxes):
    return {f: find_value(boxes, LABELS[f], PATTERNS[f]) for f in FIELDS}


def extraction_experiment(n: int = 300, seed: int = 0) -> dict:
    """Precision, recall and F1 of the two extractors on seen and unseen templates, with canonical (normalized)
    comparison, plus the proximity extractor with raw string comparison against the canonical value."""
    rng = np.random.default_rng(seed)
    train = []
    for tid in SEEN:
        b, g = make_invoice(tid, rng)
        train.append((b, g, tid))
    tmpl = template_extractor(train)
    out = {}
    for name, tids in (("seen", SEEN), ("unseen", UNSEEN)):
        stats = {k: {"tp": 0, "pred": 0, "gold": 0} for k in ("template", "proximity", "raw")}
        per_field = {f: {"tp": 0, "gold": 0} for f in FIELDS}
        for i in range(n):
            tid = tids[i % len(tids)]
            boxes, gold = make_invoice(tid, rng)
            preds = {"template": tmpl(boxes), "proximity": proximity_extractor(boxes)}
            preds["raw"] = preds["proximity"]
            for k, p in preds.items():
                for f in FIELDS:
                    stats[k]["gold"] += 1
                    if p[f] is None:
                        continue
                    stats[k]["pred"] += 1
                    got = p[f] if k == "raw" else canonical(f, p[f])
                    want = str(gold[f]) if k == "raw" else gold[f]
                    if got == want:
                        stats[k]["tp"] += 1
                        if k == "proximity":
                            per_field[f]["tp"] += 1
                    if k == "proximity":
                        per_field[f]["gold"] += 0
            for f in FIELDS:
                per_field[f]["gold"] += 1
        res = {}
        for k, s in stats.items():
            prec = s["tp"] / s["pred"] if s["pred"] else 0.0
            rec = s["tp"] / s["gold"]
            res[k] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
        res["proximity_field_recall"] = {f: per_field[f]["tp"] / per_field[f]["gold"] for f in FIELDS}
        out[name] = res
    return out


def normalization_examples() -> dict:
    texts = ("1.234.000", "1.234.000 đ", "1,234,000 VND", "1.234,50", "12.34")
    return {t: normalize_amount(t) for t in texts}


# ---------------------------------------------- section 3: classification and routing with a known generative model
TYPES = ("hóa đơn", "hợp đồng", "khiếu nại", "báo giá", "hồ sơ ứng tuyển")


def doc_model(K: int = 6, V: int = 400, specific: int = 25, boost: float = 6.0, seed: int = 0) -> np.ndarray:
    """Word distributions of K document types: a shared background plus `specific` boosted words per type, with
    neighbouring types sharing some of their boosted words (types overlap)."""
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(V))
    P = np.tile(base, (K, 1))
    for k in range(K):
        own = np.arange(k * specific, (k + 1) * specific)
        shared = np.arange(((k + 1) % K) * specific, ((k + 1) % K) * specific + specific // 5)
        P[k, own] *= boost
        P[k, shared] *= boost / 2
    return P / P.sum(1, keepdims=True)


def sample_docs(P, labels, length: int, rng) -> np.ndarray:
    return np.stack([rng.multinomial(length, P[k]) for k in labels])


def nb_fit(X, y, K: int, alpha: float = 1.0) -> np.ndarray:
    counts = np.stack([X[y == k].sum(0) for k in range(K)]) + alpha
    return np.log(counts / counts.sum(1, keepdims=True))


def posteriors(X, logP, log_prior=None) -> np.ndarray:
    ll = X @ logP.T
    if log_prior is not None:
        ll = ll + log_prior
    ll -= ll.max(1, keepdims=True)
    p = np.exp(ll)
    return p / p.sum(1, keepdims=True)


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, r)
    r = sums[inv] / cnt[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


ROUTE_COST = np.array([[0, 1, 1, 1, 1],          # rows: true type, columns: queue; contracts sent elsewhere cost 10
                       [10, 0, 10, 10, 10],
                       [1, 1, 0, 1, 1],
                       [1, 1, 1, 0, 1],
                       [1, 1, 1, 1, 0]], dtype=float)


def classification_experiment(length: int = 40, sizes=(2, 10, 50, 250), n_test: int = 20000, seed: int = 0) -> dict:
    """Learning curve of multinomial naive Bayes up to the Bayes-optimal accuracy (true parameters), cost-sensitive
    routing with ROUTE_COST, and detection of an unseen sixth type by maximum posterior and by per-word log-likelihood."""
    rng = np.random.default_rng(seed + 1)
    P = doc_model()
    K = 5
    logP_true = np.log(P[:K])
    y_test = rng.integers(0, K, n_test)
    X_test = sample_docs(P, y_test, length, rng)
    out = {"bayes_acc": float((posteriors(X_test, logP_true).argmax(1) == y_test).mean()), "curve": {}}
    for n in sizes:
        y = np.repeat(np.arange(K), n)
        X = sample_docs(P, y, length, rng)
        logP = nb_fit(X, y, K)
        out["curve"][n] = float((posteriors(X_test, logP).argmax(1) == y_test).mean())
    # cost-sensitive routing with the true posterior
    post = posteriors(X_test, logP_true)
    arg = post.argmax(1)
    mc = np.array([min_cost_route(p, ROUTE_COST) for p in post])
    out["routing"] = {rule: {"accuracy": float((r == y_test).mean()), "cost": float(ROUTE_COST[y_test, r].mean()),
                             "contract_missed": float((r[y_test == 1] != 1).mean()),
                             "sent_to_contract_wrongly": float(((r == 1) & (y_test != 1)).mean())}
                      for rule, r in (("argmax", arg), ("min_cost", mc))}
    # unseen sixth type
    X_new = sample_docs(P, np.full(5000, 5), length, rng)
    X_in = X_test[:5000]
    y = np.repeat(np.arange(K), 250)
    logP = nb_fit(sample_docs(P, y, length, rng), y, K)
    mp_in, mp_new = posteriors(X_in, logP).max(1), posteriors(X_new, logP).max(1)
    ll_in = (X_in @ logP.T).max(1) / length
    ll_new = (X_new @ logP.T).max(1) / length
    out["unknown"] = {"auroc_max_posterior": auroc(-mp_new, -mp_in), "auroc_loglik": auroc(-ll_new, -ll_in),
                      "median_maxpost_in": float(np.median(mp_in)), "median_maxpost_new": float(np.median(mp_new))}
    return out


# ---------------------------------------------- section 4: quality control
def stp_rate(field_conf_pass: float = 0.95, k: int = 10) -> float:
    return field_conf_pass ** k


def corrupt(v: int, rng) -> int:
    """Replace one random digit with a different digit (never the leading digit by zero)."""
    s = list(str(v))
    i = int(rng.integers(0, len(s)))
    choices = [d for d in "0123456789" if d != s[i] and not (i == 0 and d == "0")]
    s[i] = choices[int(rng.integers(0, len(choices)))]
    return int("".join(s))


def arithmetic_check_experiment(q: float = 0.02, n: int = 200000, seed: int = 0) -> dict:
    """Each of the three amounts is extracted with one wrong digit with probability q, independently. Measure the share
    of invoices with an error, the share of those the cross-field check flags, and the undetected error rate."""
    rng = np.random.default_rng(seed)
    err = flagged_err = flagged_ok = 0
    for _ in range(n):
        sub = int(rng.integers(100, 50000)) * 1000
        vat = round(sub * 0.10)
        tot = sub + vat
        got = [corrupt(v, rng) if rng.random() < q else v for v in (sub, vat, tot)]
        wrong = got != [sub, vat, tot]
        ok = amounts_consistent(*got)
        err += wrong
        flagged_err += wrong and not ok
        flagged_ok += (not wrong) and not ok
    return {"error_rate": err / n, "closed_error_rate": 1 - (1 - q) ** 3, "detected": flagged_err / err,
            "undetected_rate": (err - flagged_err) / n, "false_flags": flagged_ok / n}


def double_entry_experiment(p: float = 0.01, n: int = 1000000, digits: int = 8, seed: int = 0) -> dict:
    """Two independent operators key the same 8-digit amount; each makes a one-digit error with probability p.
    Mismatches are resolved by a third look. Undetected: both wrong in the same way. Closed form p^2 / (digits * 9)."""
    rng = np.random.default_rng(seed)
    a_err = rng.random(n) < p
    b_err = rng.random(n) < p
    both = np.flatnonzero(a_err & b_err)
    same = 0
    for _ in both:
        same += (rng.integers(0, digits) == rng.integers(0, digits)) and (rng.integers(0, 9) == rng.integers(0, 9))
    return {"single_error": float(a_err.mean()), "mismatch": float((a_err ^ b_err).mean() + (len(both) - same) / n),
            "undetected": same / n, "closed_undetected": p * p / (digits * 9)}
