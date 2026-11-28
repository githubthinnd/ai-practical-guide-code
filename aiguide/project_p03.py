"""Reference solution of project P03, milestones 0 and 1 (Appendix F): image-based defect detection.

Reuses the chapters "Convolutional Networks and Computer Vision" (aiguide.cnn: SmallCNN, transfer from a related product
line, TinyUNet, Grad-CAM and the planted stamp) and "Computer Vision in Manufacturing and Operations" (aiguide.vision:
operating points, anomaly detection from good images, export, quantization, lighting). This module adds what the
milestones ask for and the chapters do not report: the spread over seeds, the number of defects the segmentation model
misses entirely, recall at the cost-optimal false-alarm rate before and after export and 8-bit quantization, and latency
percentiles. Requires numpy, scikit-learn and torch.
"""
import numpy as np


# ---------------------------------------------- listings
def missed_defects(pred, truth):
    """Defective images on which the predicted mask does not touch
    the true defect at all (the defect is missed entirely)."""
    hit = (np.asarray(pred, bool) & np.asarray(truth, bool))
    return int((hit.reshape(len(hit), -1).sum(1) == 0).sum())


def recall_at_threshold(score, y, thr):
    """Recall and false-alarm rate when parts scoring above thr
    are rejected."""
    return (float((score[y == 1] > thr).mean()),
            float((score[y == 0] > thr).mean()))


def threshold_for_fpr(score_good, fpr):
    """Threshold that rejects the given share of good parts."""
    neg = np.sort(score_good)
    return float(neg[int(np.ceil((1 - fpr) * len(neg))) - 1])


def latency_percentiles(fn, x, reps=200):
    """Median and 99th percentile, in ms per batch, of fn(x)."""
    import time
    fn(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t)
    return (1000 * float(np.percentile(ts, 50)),
            1000 * float(np.percentile(ts, 99)))


# ---------------------------------------------- milestone 0
def transfer_by_seed(sizes=(20, 50, 200, 1000), seeds=(0, 1, 2), contrast: float = 0.15) -> dict:
    """As aiguide.cnn.transfer_experiment, for training from scratch and fine-tuning from the related product line, but
    keeping every seed: {n: {method: [(auc, recall at 1% false alarms), ...]}}. One CPU thread."""
    from aiguide.generative import one_thread
    with one_thread():
        return _transfer_by_seed(sizes, seeds, contrast)


def _transfer_by_seed(sizes, seeds, contrast):
    import copy
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from aiguide import cnn
    (Xp, yp, _), (Xt, yt, _) = cnn.p03_split(contrast)
    Tt = cnn.standardize(Xt)
    base = cnn.pretrained("related")
    out = {}
    for n in sizes:
        res = {"scratch": [], "finetune": []}
        for seed in seeds:
            idx = np.random.default_rng(100 + seed).choice(len(Xp), n, replace=False)
            X, y = cnn.standardize(Xp[idx]), torch.as_tensor(yp[idx])
            epochs = max(10, 4000 // n)
            torch.manual_seed(seed)
            models = {"scratch": cnn.train(cnn.SmallCNN(pool="max"), X, y, epochs=epochs, seed=seed)}
            m = copy.deepcopy(base)
            m.head = nn.Linear(32, 2)
            models["finetune"] = cnn.train(m, X, y, epochs=epochs, seed=seed)
            for k, mod in models.items():
                sc = cnn.predict_proba(mod, Tt)[:, 1]
                res[k].append((float(roc_auc_score(yt, sc)), cnn.recall_at_fpr(yt, sc)))
        out[n] = res
    return out


def segmentation_run(n_train: int = 1000, contrast: float = 0.15, epochs: int = 15, seed: int = 0) -> dict:
    """TinyUNet trained as in aiguide.cnn.segmentation_experiment, at the project's contrast; pooled IoU and Dice on the
    defective test images, the number of defects missed entirely, overall and by kind (scratch, spot). One CPU thread."""
    from aiguide.generative import one_thread
    with one_thread():
        return _segmentation_run(n_train, contrast, epochs, seed)


def _segmentation_run(n_train, contrast, epochs, seed):
    import torch
    import torch.nn as nn
    from aiguide import cnn
    from aiguide.datasets import p03_surfaces
    (Xp, _, Mp), _ = cnn.p03_split(contrast)
    Xt, yt, Mt, kt = p03_surfaces(n=2000, seed=2028, contrast=contrast)
    X, M = cnn.standardize(Xp[:n_train]), torch.as_tensor(Mp[:n_train]).unsqueeze(1)
    share = float(M.mean())
    torch.manual_seed(seed)
    model = cnn.TinyUNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(seed)
    pos_weight = torch.tensor((1 - share) / share)
    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen)
        for s in range(0, n_train, 32):
            idx = perm[s:s + 32]
            loss = nn.functional.binary_cross_entropy_with_logits(model(X[idx]), M[idx], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    d = yt == 1
    with torch.no_grad():
        pred = model(cnn.standardize(Xt[d])).squeeze(1).numpy() > 0
    sc = cnn.mask_scores(pred, Mt[d])
    k = kt[d]
    return {"n_defective": int(d.sum()), "iou": sc["iou"], "dice": sc["dice"], "missed": missed_defects(pred, Mt[d]),
            "missed_scratch": missed_defects(pred[k == 1], Mt[d][k == 1]), "n_scratch": int((k == 1).sum()),
            "missed_spot": missed_defects(pred[k == 2], Mt[d][k == 2]), "n_spot": int((k == 2).sum())}


# ---------------------------------------------- milestone 1
def edge_check(fpr: float = 0.023, seed: int = 0, n_check: int = 256) -> dict:
    """Base model of aiguide.vision: export with torch.export (ONNX is not installed in code/.venv) and compare outputs on
    n_check test images; quantize weights to 8 bits. The threshold is set on the fp32 scores at the given false-alarm
    rate and kept fixed after export and quantization, as on a deployed line; recall and false-alarm rate of each."""
    import torch
    from aiguide import vision as V
    from aiguide.generative import one_thread
    _, (Xt, yt, _) = V._data()
    with one_thread():
        m = V.base_model(seed=seed)
        T = V.prep(Xt)
        with torch.no_grad():
            exported = torch.export.export(m, (T[:n_check],)).module()
            diff = float((exported(T[:n_check]) - m(T[:n_check])).abs().max())
            q = V.quantize_weights(m, 8)
            def run_static(x):                                 # the exported program has a fixed batch of n_check
                pad = (-len(x)) % n_check
                xp = torch.cat([x, x[:pad]]) if pad else x
                return torch.cat([exported(xp[i:i + n_check]) for i in range(0, len(xp), n_check)])[:len(x)]
            s = {"fp32": torch.softmax(m(T), 1)[:, 1].numpy(), "exported": torch.softmax(run_static(T), 1)[:, 1].numpy(),
                 "int8": torch.softmax(q(T), 1)[:, 1].numpy()}
    thr = threshold_for_fpr(s["fp32"][yt == 0], fpr)
    out = {"max_diff": diff, "threshold": thr, "max_prob_diff_all": float(np.abs(s["exported"] - s["fp32"]).max()),
           "n_good": int((yt == 0).sum())}
    for k, v in s.items():
        rec, fa = recall_at_threshold(v, yt, thr)
        out[k] = {"recall": rec, "fpr": fa, "auc": V.auroc(v[yt == 1], v[yt == 0])}
    return out


def latency_table(seed: int = 0, batches=(1, 64), reps: int = 200) -> dict:
    """Wall-clock ms per batch (p50, p99) of the base model in eager PyTorch on one CPU thread. Machine-dependent."""
    import torch
    from aiguide import vision as V
    from aiguide.generative import one_thread
    m = V.base_model(seed=seed)
    with one_thread(), torch.no_grad():
        out = {}
        for b in batches:
            x = torch.randn(b, 1, 32, 32)
            out[b] = latency_percentiles(m, x, reps)
    return out
