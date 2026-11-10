"""Computer vision in manufacturing and operations (chapter: Computer Vision in Manufacturing and Operations).

All experiments use the procedurally generated surfaces of project P03 (aiguide.datasets.p03_surfaces), whose defects are
planted, and the SmallCNN of the CNN chapter: operating points at a realistic defect rate, anomaly detection from good
images only against supervised training with few defect labels and against a defect type never seen in training,
export and weight quantization for the edge, tiling of large images, and lighting and motion-blur shifts.
Requires numpy and torch.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def ppv(prevalence, recall, fpr):
    """Share of rejected parts that are really defective."""
    tp = prevalence * recall
    fp = (1 - prevalence) * fpr
    return tp / (tp + fp)


def patches(img, k=3):
    """All k x k patches of an image as rows, each minus its mean."""
    v = np.lib.stride_tricks.sliding_window_view(img, (k, k))
    p = v.reshape(-1, k * k)
    return p - p.mean(axis=1, keepdims=True)


def fit_patch_gaussian(good_images, k=3, eps=1e-6):
    """Gaussian model of the patches of defect-free images."""
    P = np.concatenate([patches(im, k) for im in good_images])
    mu = P.mean(axis=0)
    cov = np.cov(P - mu, rowvar=False) + eps * np.eye(k * k)
    return mu, np.linalg.inv(cov)


def anomaly_score(img, mu, prec, k=3):
    """Largest squared Mahalanobis distance of a patch."""
    d = patches(img, k) - mu
    return float(np.einsum("ij,jk,ik->i", d, prec, d).max())


def n_tiles(h, w, tile, stride):
    """Tiles needed to cover an h x w image with overlap."""
    rows = math.ceil((h - tile) / stride) + 1
    cols = math.ceil((w - tile) / stride) + 1
    return rows * cols


def blur_pixels(speed_mm_s, exposure_s, mm_per_pixel):
    """Motion blur, in pixels, of a part moving during exposure."""
    return speed_mm_s * exposure_s / mm_per_pixel


# ---------------------------------------------- shared helpers
CONTRAST = 0.15


def auroc(pos, neg) -> float:
    from aiguide.docai import auroc as a
    return a(np.asarray(pos, dtype=float), np.asarray(neg, dtype=float))


def _data(contrast: float = CONTRAST):
    from aiguide.cnn import p03_split
    return p03_split(contrast)


def base_model(n_train: int = 1000, seed: int = 0, contrast: float = CONTRAST, normalize: str = "fixed",
               augment: bool = False):
    """SmallCNN (max pooling) trained on n_train labelled P03 images. normalize: 'fixed' ((x - 0.5) / 0.1) or 'image'
    (each image minus its mean, divided by its standard deviation). augment: multiply each training image by a random
    gain in [0.6, 1.4] before normalization."""
    import torch
    from aiguide import cnn
    from aiguide.generative import one_thread
    (Xp, yp, _), _ = _data(contrast)
    idx = np.random.default_rng(100 + seed).choice(len(Xp), n_train, replace=False)
    X = Xp[idx]
    if augment:
        g = np.random.default_rng(seed + 5).uniform(0.6, 1.4, (len(X), 1, 1)).astype(np.float32)
        X = np.clip(np.concatenate([X, X * g]), 0, 1)
        y = np.concatenate([yp[idx], yp[idx]])
    else:
        y = yp[idx]
    with one_thread():
        torch.manual_seed(seed)
        m = cnn.train(cnn.SmallCNN(pool="max"), prep(X, normalize), torch.as_tensor(y), epochs=10, seed=seed)
    return m


def prep(X, normalize: str = "fixed"):
    from aiguide import cnn
    X = np.asarray(X, dtype=np.float32)
    if normalize == "image":
        mu = X.mean(axis=(1, 2), keepdims=True)
        sd = X.std(axis=(1, 2), keepdims=True) + 1e-6
        return cnn.to_tensor((X - mu) / sd)
    return cnn.standardize(X)


def scores(model, X, normalize: str = "fixed") -> np.ndarray:
    from aiguide import cnn
    return cnn.predict_proba(model, prep(X, normalize))[:, 1]


# ---------------------------------------------- section 1: operating points at a realistic defect rate
def operating_points(prevalence: float = 0.005, fprs=(0.01, 0.02, 0.05, 0.10), c_escape: float = 50.0,
                     c_false_reject: float = 1.0, seed: int = 0) -> dict:
    """Recall of the base model on the P03 test set at fixed false-alarm rates, and what they mean at the given defect
    rate: PPV, escapes and false rejects per million parts, cost per 1000 parts. Also the threshold of least cost."""
    _, (Xt, yt, _) = _data()
    s = scores(base_model(seed=seed), Xt)
    pos, neg = s[yt == 1], np.sort(s[yt == 0])
    out = {"auc": auroc(pos, neg), "no_inspection_cost": 1000 * prevalence * c_escape}

    def row(fpr_target):
        thr = neg[int(np.ceil((1 - fpr_target) * len(neg))) - 1]
        rec = float((pos > thr).mean())
        fpr = float((neg > thr).mean())
        return {"recall": rec, "fpr": fpr, "ppv": ppv(prevalence, rec, fpr), "ppv_balanced": ppv(0.5, rec, fpr),
                "escapes_ppm": 1e6 * prevalence * (1 - rec), "false_rejects_ppm": 1e6 * (1 - prevalence) * fpr,
                "cost_per_1000": 1000 * (prevalence * (1 - rec) * c_escape + (1 - prevalence) * fpr * c_false_reject)}
    for f in fprs:
        out[f] = row(f)
    grid = [k / 1000 for k in range(0, 501)]
    best = min(grid, key=lambda f: row(f)["cost_per_1000"] if f > 0 else 1e9)
    out["best"] = dict(row(best), target=best)
    return out


# ---------------------------------------------- section 2: anomaly detection and few labels
def add_novel(images, contrast: float, kind: str = "ring", seed: int = 0):
    """A defect type absent from training. 'ring': a thin bright ring of radius 3-4 px. 'stain': a wide, faint dark
    patch with soft edges (a Gaussian bump of standard deviation 4 px and depth `contrast`)."""
    rng = np.random.default_rng(seed)
    size = images.shape[1]
    yy, xx = np.mgrid[0:size, 0:size]
    out = images.copy()
    for i in range(len(out)):
        cx, cy = rng.uniform(8, size - 8, 2)
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        if kind == "ring":
            r = rng.uniform(3, 4)
            out[i] = np.clip(out[i] + contrast * (np.abs(np.sqrt(d2) - r) <= 0.6), 0, 1)
        else:
            out[i] = np.clip(out[i] - contrast * np.exp(-d2 / (2 * 4.0 ** 2)), 0, 1)
    return out


def anomaly_experiment(n_good: int = 500, label_counts=(5, 20, 100), seeds=(0, 1, 2), contrast: float = CONTRAST) -> dict:
    """AUROC on the P03 test set (known defect types) and on good test images against the same images with a novel
    defect, for: the pixel range of the image; the patch Gaussian (3 x 3 and 5 x 5) fitted on n_good defect-free images;
    SmallCNN trained on n_good good images plus k labelled defects (mean over seeds)."""
    import torch
    from aiguide import cnn
    from aiguide.generative import one_thread
    (Xp, yp, _), (Xt, yt, _) = _data(contrast)
    good = Xp[yp == 0][:n_good]
    bad_pool = Xp[yp == 1]
    Xg = Xt[yt == 0]
    Xring = add_novel(Xg, contrast, "ring", seed=7)
    Xstain = add_novel(Xg, contrast, "stain", seed=8)
    out = {}

    def both(score_fn):
        s = score_fn(Xt)
        sg = score_fn(Xg)
        return {"known": auroc(s[yt == 1], s[yt == 0]), "ring": auroc(score_fn(Xring), sg),
                "stain": auroc(score_fn(Xstain), sg)}
    out["range"] = both(lambda X: X.max(axis=(1, 2)) - X.min(axis=(1, 2)))
    for k in (3, 5):
        mu, prec = fit_patch_gaussian(good, k)
        out[f"patch{k}"] = both(lambda X, mu=mu, prec=prec, k=k: np.array([anomaly_score(im, mu, prec, k) for im in X]))
    with one_thread():
        for n_lab in label_counts:
            res = {"known": [], "ring": [], "stain": []}
            for seed in seeds:
                idx = np.random.default_rng(200 + seed).choice(len(bad_pool), n_lab, replace=False)
                reps = max(1, n_good // n_lab)                       # oversample the few defects to balance classes
                X = np.concatenate([good] + [bad_pool[idx]] * reps)
                y = np.concatenate([np.zeros(len(good), np.int64), np.ones(n_lab * reps, np.int64)])
                torch.manual_seed(seed)
                m = cnn.train(cnn.SmallCNN(pool="max"), prep(X), torch.as_tensor(y), epochs=10, seed=seed)
                r = both(lambda X, m=m: scores(m, X))
                for key in res:
                    res[key].append(r[key])
            out[f"supervised{n_lab}"] = {k: float(np.mean(v)) for k, v in res.items()}
    return out


# ---------------------------------------------- section 3: edge deployment
def quantize_weights(model, bits: int = 8):
    """Copy of the model with every weight tensor rounded to `bits`-bit integers (symmetric, per tensor)."""
    import copy
    import torch
    q = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for p in q.parameters():
            scale = p.abs().max() / qmax
            p.copy_(torch.round(p / scale).clamp(-qmax, qmax) * scale)
    return q


def edge_experiment(seed: int = 0) -> dict:
    """Export the base model with torch.export and check it gives the same outputs; quantize its weights to 8 and 4
    bits and measure AUC and recall at 1% false alarms; count parameters and bytes."""
    import io
    import torch
    from aiguide import cnn
    _, (Xt, yt, _) = _data()
    m = base_model(seed=seed)
    T = prep(Xt)
    with torch.no_grad():
        program = torch.export.export(m, (T[:256],))
        buf = io.BytesIO()
        torch.export.save(program, buf)
        diff = float((program.module()(T[:256]) - m(T[:256])).abs().max())
    n_params = cnn.count_params(m)
    out = {"params": n_params, "bytes_fp32": 4 * n_params, "bytes_int8": n_params, "export_max_diff": diff,
           "export_ok": buf.getbuffer().nbytes > 0}
    for name, mod in (("fp32", m), ("int8", quantize_weights(m, 8)), ("int4", quantize_weights(m, 4))):
        s = scores(mod, Xt)
        out[name] = {"auc": auroc(s[yt == 1], s[yt == 0]), "recall_1pct": cnn.recall_at_fpr(yt, s)}
    return out


def tiling_example(h: int = 3000, w: int = 4096, tile: int = 256, stride: int = 224, ms_per_tile: float = 4.0,
                   parts_per_min: float = 60.0, overhead_ms: float = 150.0) -> dict:
    n = n_tiles(h, w, tile, stride)
    budget = 60000 / parts_per_min
    return {"tiles": n, "inference_ms": n * ms_per_tile, "total_ms": n * ms_per_tile + overhead_ms, "budget_ms": budget,
            "max_ms_per_tile": (budget - overhead_ms) / n, "megapixels": h * w / 1e6,
            "raw_mbit_s": h * w * 8 * parts_per_min / 60 / 1e6}


def cpu_latency(batches=(1, 64), reps: int = 30, seed: int = 0) -> dict:
    """Wall-clock milliseconds per image of the base model on one CPU thread, for several batch sizes (median of reps).
    Machine-dependent: tests only assert relations."""
    import time
    import torch
    from aiguide.generative import one_thread
    m = base_model(seed=seed)
    out = {}
    with one_thread(), torch.no_grad():
        for b in batches:
            x = torch.randn(b, 1, 32, 32)
            m(x)
            ts = []
            for _ in range(reps):
                t = time.perf_counter()
                m(x)
                ts.append(time.perf_counter() - t)
            out[b] = 1000 * float(np.median(ts)) / b
    return out


# ---------------------------------------------- section 4: lighting and motion blur
def motion_blur(X, length: int):
    """Horizontal box blur of the given length in pixels (length 1 leaves the image unchanged)."""
    if length <= 1:
        return X
    k = np.ones(length) / length
    return np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 2, X).astype(np.float32)


def lighting_experiment(gains=(0.6, 0.8, 1.0, 1.2, 1.4), seed: int = 0) -> dict:
    """AUROC on the P03 test set when every test image is multiplied by a gain (a change of illumination or exposure),
    for three models trained under nominal lighting: fixed normalization; per-image normalization; fixed normalization
    with gain augmentation."""
    _, (Xt, yt, _) = _data()
    models = {"fixed": (base_model(seed=seed), "fixed"), "per_image": (base_model(seed=seed, normalize="image"), "image"),
              "augmented": (base_model(seed=seed, augment=True), "fixed")}
    out = {}
    for name, (m, norm) in models.items():
        out[name] = {}
        for g in gains:
            s = scores(m, np.clip(Xt * g, 0, 1), norm)
            out[name][g] = auroc(s[yt == 1], s[yt == 0])
    return out


def blur_experiment(lengths=(1, 2, 4, 8), seed: int = 0) -> dict:
    """AUROC of the base model when test images are blurred horizontally over `length` pixels, overall and separately
    for scratches (thin, about 1 px wide) and spots (disks of radius 1.5-3 px)."""
    from aiguide.datasets import p03_surfaces
    Xt, yt, _, kt = p03_surfaces(n=2000, seed=2028, contrast=CONTRAST)
    m = base_model(seed=seed)
    out = {}
    for L in lengths:
        s = scores(m, motion_blur(Xt, L))
        out[L] = {"all": auroc(s[yt == 1], s[yt == 0]), "scratch": auroc(s[kt == 1], s[yt == 0]),
                  "spot": auroc(s[kt == 2], s[yt == 0])}
    return out
