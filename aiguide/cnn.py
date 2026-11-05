"""Convolutional networks and computer vision (chapter: Convolutional Networks and Computer Vision).

Every experiment uses images whose content is known: a glyph placed at a known position, procedural surfaces
with a planted defect and its pixel mask (project P03, aiguide.datasets.p03_surfaces), and a planted shortcut.
So translation equivariance, receptive fields, transfer learning, segmentation and saliency maps can all be
checked against the truth. Runs on CPU. Requires numpy, torch and scikit-learn.
"""
import numpy as np
import torch
from torch import nn


# ---------------------------------------------- listings
def conv2d(x, k, stride=1, padding=0):
    """2-D cross-correlation, the operation deep learning
    libraries call convolution: slide k over x, sum products."""
    x = np.pad(x, padding)
    kh, kw = k.shape
    oh = (x.shape[0] - kh) // stride + 1
    ow = (x.shape[1] - kw) // stride + 1
    out = np.empty((oh, ow))
    for i in range(oh):
        for j in range(ow):
            r, c = i * stride, j * stride
            out[i, j] = (x[r:r + kh, c:c + kw] * k).sum()
    return out


class SmallCNN(nn.Module):
    """Three 3x3 convolution stages, global pooling (average
    or max), one linear layer: about 6 thousand parameters."""
    def __init__(self, n_classes=2, c=(8, 16, 32), pool="avg"):
        super().__init__()
        self.pool = pool
        self.features = nn.Sequential(
            nn.Conv2d(1, c[0], 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c[0], c[1], 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c[1], c[2], 3, padding=1), nn.ReLU())
        self.head = nn.Linear(c[2], n_classes)

    def pooled(self, f):
        if self.pool == "max":
            return f.amax(dim=(2, 3))
        return f.mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.pooled(self.features(x)))


def iou(a, b):
    """Intersection over union of boxes (x1, y1, x2, y2)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def nms(boxes, scores, threshold=0.5):
    """Non-maximum suppression: keep the best box, drop boxes
    overlapping it by more than the threshold, repeat."""
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) <= threshold for j in keep):
            keep.append(i)
    return keep


def grad_cam(model, x, target):
    """Grad-CAM: weight each feature map of the last conv
    layer by its average gradient for the target class."""
    fmap = model.features(x)
    fmap.retain_grad()
    logit = model.head(model.pooled(fmap))[:, target].sum()
    logit.backward()
    w = fmap.grad.mean(dim=(2, 3), keepdim=True)
    return torch.relu((w * fmap).sum(dim=1)).detach()


# ---------------------------------------------- helpers
def out_size(i: int, k: int, s: int = 1, p: int = 0) -> int:
    return (i + 2 * p - k) // s + 1


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_tensor(X) -> torch.Tensor:
    return torch.as_tensor(np.asarray(X, np.float32)).unsqueeze(1)


def train(model, X, y, epochs=20, lr=3e-3, batch=64, seed=0, params=None, weight_decay=0.0):
    """Adam with mini-batches; X as (n, 1, h, w) tensor, y as long tensor. Returns the model."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(X)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X, batch=512) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(X[s:s + batch]), dim=1) for s in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def recall_at_fpr(y, score, fpr=0.01) -> float:
    """Share of defective items caught when the threshold lets through the given share of good items as alarms."""
    neg = np.sort(score[y == 0])
    thr = neg[int(np.ceil((1 - fpr) * len(neg))) - 1]
    return float((score[y == 1] > thr).mean())


# ---------------------------------------------- 1. convolution by hand
def edge_example():
    """Worked example: a 5 x 5 image with a vertical edge, a 3 x 3 vertical-edge kernel."""
    x = np.array([[0, 0, 0, 1, 1]] * 5, dtype=float)
    k = np.array([[1, 0, -1]] * 3, dtype=float)
    return x, k, conv2d(x, k), conv2d(x, k, stride=2, padding=1)


def equivariance_check(seed: int = 0) -> dict:
    """Shift the input of a random conv layer by (2, 3) pixels: the output shifts by the same amount
    (exactly, away from the border). A dense layer has no such property."""
    torch.manual_seed(seed)
    conv = nn.Conv2d(1, 4, 3, padding=1)
    x = torch.zeros(1, 1, 16, 16)
    x[0, 0, 4:7, 4:7] = torch.randn(3, 3)
    xs = torch.roll(x, shifts=(2, 3), dims=(2, 3))
    with torch.no_grad():
        y, ys = conv(x), conv(xs)
    return {"max_diff": float((torch.roll(y, shifts=(2, 3), dims=(2, 3)) - ys).abs().max())}


def receptive_field(layers) -> list:
    """Receptive field r and jump j after each (kernel, stride) layer: r += (k - 1) * j, j *= s."""
    r, j, out = 1, 1, []
    for k, s in layers:
        r += (k - 1) * j
        j *= s
        out.append((r, j))
    return out


def empirical_receptive_field(seed: int = 0) -> int:
    """Width of the input region with a non-zero gradient for the centre unit of SmallCNN's last feature map."""
    torch.manual_seed(seed)
    m = SmallCNN()
    x = torch.randn(1, 1, 64, 64, requires_grad=True)
    f = m.features(x)
    f[0, :, f.shape[2] // 2, f.shape[3] // 2].sum().backward()
    cols = (x.grad[0, 0].abs().sum(0) > 0).nonzero().flatten()
    return int(cols.max() - cols.min() + 1)


# ---------------------------------------------- inductive bias: a glyph at unseen positions
GLYPHS = [np.array([[0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]], np.float32),
          np.array([[1, 0, 0, 0, 1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0, 1]], np.float32)]


def glyph_images(n: int, side: str, seed: int, size: int = 24, noise: float = 0.3):
    """A plus or a cross (label 0/1) on Gaussian noise, its top-left corner drawn in the left or right half."""
    rng = np.random.default_rng(seed)
    X = noise * rng.standard_normal((n, size, size)).astype(np.float32)
    y = rng.integers(0, 2, n)
    half = size // 2
    for i in range(n):
        c = rng.integers(0, half - 5 + 1) if side == "left" else rng.integers(half, size - 5 + 1)
        r = rng.integers(0, size - 5 + 1)
        X[i, r:r + 5, c:c + 5] += GLYPHS[y[i]]
    return X, y


class MLP(nn.Module):
    def __init__(self, d_in, hidden=128, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def shift_experiment(n_train: int = 2000, n_test: int = 1000, seed: int = 0) -> dict:
    """Train on glyphs in the left half only; test on the left half and on the right half."""
    Xtr, ytr = glyph_images(n_train, "left", seed)
    Xl, yl = glyph_images(n_test, "left", seed + 1)
    Xr, yr = glyph_images(n_test, "right", seed + 2)
    out = {}
    for name, make in (("mlp", lambda: MLP(24 * 24)), ("cnn", lambda: SmallCNN())):
        torch.manual_seed(seed)
        m = train(make(), to_tensor(Xtr), torch.as_tensor(ytr), epochs=15, seed=seed)
        acc = lambda X, y: float((predict_proba(m, to_tensor(X)).argmax(1) == y).mean())
        out[name] = {"left": acc(Xl, yl), "right": acc(Xr, yr), "params": count_params(m)}
    return out


# ---------------------------------------------- 3. architectures: parameter counts
VGG16 = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]


def vgg_params(cfg=VGG16, n_classes: int = 1000, size: int = 224) -> dict:
    """Parameters of a VGG network counted layer by layer: 3x3 convolutions with bias, then three dense layers."""
    c_in, conv, side = 3, 0, size
    for v in cfg:
        if v == "M":
            side //= 2
        else:
            conv += 9 * c_in * v + v
            c_in = v
    flat = c_in * side * side
    dense = [flat * 4096 + 4096, 4096 * 4096 + 4096, 4096 * n_classes + n_classes]
    return {"conv": conv, "dense": dense, "total": conv + sum(dense), "flat": flat}


class BasicBlock(nn.Module):
    """ResNet basic block: two 3x3 conv + BatchNorm, identity (or 1x1 projection) shortcut."""
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.short = (nn.Identity() if stride == 1 and c_in == c_out else
                      nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))

    def forward(self, x):
        return torch.relu(self.f(x) + self.short(x))


def resnet18(n_classes: int = 1000) -> nn.Module:
    layers = [nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
    c = 64
    for c_out, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
        layers += [BasicBlock(c, c_out, stride), BasicBlock(c_out, c_out)]
        c = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, n_classes))


# ---------------------------------------------- 4. transfer learning on P03
def shapes_source(n: int = 8000, seed: int = 11, size: int = 32):
    """Pretraining task: 4 classes of primitives (line, circle outline, filled square, cross) at random position,
    size and orientation on plain Gaussian noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    X = (0.5 + 0.1 * rng.standard_normal((n, size, size))).astype(np.float32)
    y = rng.integers(0, 4, n)
    for i in range(n):
        cx, cy = rng.uniform(8, size - 8, 2)
        a = rng.uniform(0, np.pi)
        s = rng.uniform(3, 7)
        ux, uy = np.cos(a), np.sin(a)
        u, v = (xx - cx) * ux + (yy - cy) * uy, -(xx - cx) * uy + (yy - cy) * ux
        if y[i] == 0:
            m = (np.abs(u) <= s) & (np.abs(v) <= 0.6)
        elif y[i] == 1:
            m = np.abs(np.hypot(u, v) - s) <= 0.7
        elif y[i] == 2:
            m = (np.abs(u) <= s * 0.6) & (np.abs(v) <= s * 0.6)
        else:
            m = ((np.abs(u) <= s) & (np.abs(v) <= 0.6)) | ((np.abs(v) <= s) & (np.abs(u) <= 0.6))
        X[i] += (0.4 if rng.random() < 0.5 else -0.4) * m
    return np.clip(X, 0, 1), y


def standardize(X):
    """Surfaces have mean 0.5 and pixel standard deviation about 0.1: centre and scale them."""
    return to_tensor((np.asarray(X) - 0.5) / 0.1)


def other_line(n: int = 8000, seed: int = 3000):
    """Related source task: another product line, coarser texture (4 x 4 field), stronger defects, many labels."""
    from aiguide.datasets import p03_surfaces
    X, y, _, _ = p03_surfaces(n=n, seed=seed, contrast=0.25, cells=4)
    return X, y


def pretrained(source: str, seed: int = 0) -> nn.Module:
    """SmallCNN (max pooling) trained for 10 epochs on the related or the unrelated source task."""
    X, y = other_line() if source == "related" else shapes_source()
    torch.manual_seed(seed)
    m = SmallCNN(n_classes=int(y.max()) + 1, pool="max")
    return train(m, standardize(X), torch.as_tensor(y), epochs=10, seed=seed)


def p03_split(contrast: float, n_pool: int = 3000, n_test: int = 2000):
    from aiguide.datasets import p03_surfaces
    Xp, yp, Mp, kp = p03_surfaces(n=n_pool, seed=2027, contrast=contrast)
    Xt, yt, Mt, kt = p03_surfaces(n=n_test, seed=2028, contrast=contrast)
    return (Xp, yp, Mp), (Xt, yt, Mt)


def transfer_experiment(sizes=(20, 50, 200, 1000), seeds=(0, 1, 2), contrast: float = 0.15) -> dict:
    """Mean test AUC and recall at 1% false alarms on P03, by number of labelled training images, for: training from
    scratch; a linear probe on frozen features of the related source; fine-tuning all weights from the related source;
    fine-tuning from the unrelated source (shapes on plain noise)."""
    import copy
    from sklearn.metrics import roc_auc_score
    (Xp, yp, _), (Xt, yt, _) = p03_split(contrast)
    Tt = standardize(Xt)
    bases = {"related": pretrained("related"), "unrelated": pretrained("unrelated")}
    out = {}
    for n in sizes:
        res = {k: [] for k in ("scratch", "probe", "finetune", "unrelated")}
        for seed in seeds:
            idx = np.random.default_rng(100 + seed).choice(len(Xp), n, replace=False)
            X, y = standardize(Xp[idx]), torch.as_tensor(yp[idx])
            epochs = max(10, 4000 // n)
            torch.manual_seed(seed)
            models = {"scratch": train(SmallCNN(pool="max"), X, y, epochs=epochs, seed=seed)}
            for key, src, frozen in (("probe", "related", True), ("finetune", "related", False),
                                     ("unrelated", "unrelated", False)):
                m = copy.deepcopy(bases[src])
                m.head = nn.Linear(32, 2)
                params = m.head.parameters() if frozen else None
                models[key] = train(m, X, y, epochs=epochs, seed=seed, params=params)
            for k, mod in models.items():
                sc = predict_proba(mod, Tt)[:, 1]
                res[k].append((roc_auc_score(yt, sc), recall_at_fpr(yt, sc)))
        out[n] = {k: tuple(float(np.mean([r[i] for r in v])) for i in range(2)) for k, v in res.items()}
    return out


# ---------------------------------------------- 5. segmentation of defects
class TinyUNet(nn.Module):
    """Encoder (two conv stages, one 2x down-sampling), decoder (up-sampling), skip connection, one logit per pixel."""
    def __init__(self, c=16):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(c, 2 * c, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.ReLU())
        self.up = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, 1, 1))

    def forward(self, x):
        e1 = self.enc1(x)
        return self.dec(torch.cat([self.up(self.enc2(e1)), e1], dim=1))


def mask_scores(pred, truth) -> dict:
    """Pixel accuracy, IoU and Dice of binary masks, pooled over all pixels."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    inter, union = (pred & truth).sum(), (pred | truth).sum()
    return {"accuracy": float((pred == truth).mean()), "iou": float(inter / union) if union else 1.0,
            "dice": float(2 * inter / (pred.sum() + truth.sum())) if pred.sum() + truth.sum() else 1.0}


def segmentation_experiment(n_train: int = 1000, contrast: float = 0.2, epochs: int = 15, seed: int = 0) -> dict:
    """Train TinyUNet with pixel-wise binary cross-entropy (positive pixels up-weighted by the background/defect
    ratio) on P03 masks; score on the test images that contain a defect, against the all-background prediction."""
    (Xp, yp, Mp), (Xt, yt, Mt) = p03_split(contrast)
    X, M = standardize(Xp[:n_train]), torch.as_tensor(Mp[:n_train]).unsqueeze(1)
    share = float(M.mean())
    torch.manual_seed(seed)
    model = TinyUNet()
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
        logits = model(standardize(Xt[d])).squeeze(1).numpy()
    return {"defect_pixel_share": float(Mt[d].mean()), "train_share": share, "model": mask_scores(logits > 0, Mt[d]),
            "background": mask_scores(np.zeros_like(Mt[d]), Mt[d]), "params": count_params(model)}


# ---------------------------------------------- 6. Vision Transformer
class TinyViT(nn.Module):
    """Patches of p x p pixels, linear embedding, learned position embeddings, Transformer encoder, mean of tokens."""
    def __init__(self, size=24, patch=4, dim=48, depth=2, heads=4, n_classes=2):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(patch * patch, dim)
        self.pos = nn.Parameter(torch.zeros(1, (size // patch) ** 2, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        p = self.patch
        t = x.unfold(2, p, p).unfold(3, p, p).reshape(x.shape[0], -1, p * p)
        return self.head(self.encoder(self.embed(t) + self.pos).mean(dim=1))


def vit_experiment(sizes=(500, 4000), seed: int = 0) -> dict:
    """CNN versus ViT on the glyph task: accuracy on the left half (seen positions) and on the right half (unseen
    positions), by number of training images."""
    Xl, yl = glyph_images(1000, "left", seed + 1)
    Xr, yr = glyph_images(1000, "right", seed + 2)
    out = {}
    for n in sizes:
        Xtr, ytr = glyph_images(n, "left", seed)
        for name, make in (("cnn", lambda: SmallCNN()), ("vit", lambda: TinyViT())):
            torch.manual_seed(seed)
            m = train(make(), to_tensor(Xtr), torch.as_tensor(ytr), epochs=max(15, 30000 // n), seed=seed, lr=1e-3)
            acc = lambda X, y: float((predict_proba(m, to_tensor(X)).argmax(1) == y).mean())
            out[(name, n)] = {"left": acc(Xl, yl), "right": acc(Xr, yr), "params": count_params(m)}
    return out


# ---------------------------------------------- 7. interpreting a defect classifier; a planted shortcut
def add_marker(X, flags):
    """A bright 3 x 3 square in the top-left corner (a station stamp) on the flagged images."""
    X = X.copy()
    X[flags.astype(bool), 1:4, 1:4] = 1.0
    return X


def cam_hits(model, X, M, dilate: int = 2) -> tuple:
    """Pointing game: share of images whose Grad-CAM maximum (up-sampled to pixels) lies on the defect mask (dilated
    by `dilate` pixels), and share whose maximum lies in the 8 x 8 top-left corner."""
    cam = grad_cam(model, standardize(X), 1)
    up = nn.functional.interpolate(cam.unsqueeze(1), size=X.shape[1:], mode="bilinear", align_corners=False)[:, 0]
    flat = up.reshape(len(X), -1).argmax(1).numpy()
    r, c = flat // X.shape[2], flat % X.shape[2]
    Md = torch.nn.functional.max_pool2d(torch.as_tensor(M).unsqueeze(1), 2 * dilate + 1, 1, dilate)[:, 0].numpy()
    on = Md[np.arange(len(X)), r, c] > 0
    return float(on.mean()), float(((r < 8) & (c < 8)).mean())


def shortcut_experiment(n_train: int = 1000, contrast: float = 0.15, seed: int = 0) -> dict:
    """Train two P03 classifiers: on clean images, and on images where the stamp marks 95% of defective and 5% of good
    items. Test AUC on images stamped by the same biased rule (a validation set from the same pipeline), on clean images,
    and on images where the stamp is independent of the label (on half of them); Grad-CAM pointing game on clean test
    defects and on the independently stamped ones."""
    from sklearn.metrics import roc_auc_score
    (Xp, yp, Mp), (Xt, yt, Mt) = p03_split(contrast)
    rng = np.random.default_rng(seed)
    X, y = Xp[:n_train], yp[:n_train]
    stamped = add_marker(X, rng.random(n_train) < np.where(y == 1, 0.95, 0.05))
    Xt_ind = add_marker(Xt, rng.random(len(Xt)) < 0.5)
    Xt_bias = add_marker(Xt, rng.random(len(Xt)) < np.where(yt == 1, 0.95, 0.05))
    out = {}
    for name, Xtrain in (("clean", X), ("stamped", stamped)):
        torch.manual_seed(seed)
        m = train(SmallCNN(pool="max"), standardize(Xtrain), torch.as_tensor(y), epochs=15, seed=seed)
        res = {}
        for tname, T in (("biased", Xt_bias), ("clean", Xt), ("independent", Xt_ind)):
            res[tname] = float(roc_auc_score(yt, predict_proba(m, standardize(T))[:, 1]))
        d = yt == 1
        res["cam_clean"] = cam_hits(m, Xt[d], Mt[d])
        res["cam_independent"] = cam_hits(m, Xt_ind[d], Mt[d])
        out[name] = res
    return out


# ---------------------------------------------- figure coordinates
def transfer_curves() -> dict:
    """Figure: mean test AUC (3 decimals) against the number of labelled images, one curve per strategy."""
    r = transfer_experiment()
    return {k: [(n, round(r[n][k][0], 3)) for n in sorted(r)] for k in ("scratch", "probe", "finetune", "unrelated")}


# ---------------------------------------------- 2. global pooling for small defects
def pooling_experiment(n_train: int = 1000, contrast: float = 0.15, seeds=(0, 1, 2)) -> dict:
    """Mean test AUC of SmallCNN trained from scratch on P03 with global average versus global max pooling."""
    from sklearn.metrics import roc_auc_score
    (Xp, yp, _), (Xt, yt, _) = p03_split(contrast)
    X, y, Tt = standardize(Xp[:n_train]), torch.as_tensor(yp[:n_train]), standardize(Xt)
    out = {}
    for pool in ("avg", "max"):
        aucs = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = train(SmallCNN(pool=pool), X, y, epochs=15, seed=seed)
            aucs.append(roc_auc_score(yt, predict_proba(m, Tt)[:, 1]))
        out[pool] = (float(np.mean(aucs)), float(min(aucs)), float(max(aucs)))
    return out


def layer_shapes(size: int = 32) -> list:
    """Output shape and parameter count of each SmallCNN layer for a size x size input."""
    m = SmallCNN()
    x = torch.zeros(1, 1, size, size)
    rows = []
    for layer in m.features:
        x = layer(x)
        rows.append((type(layer).__name__, tuple(x.shape[1:]), count_params(layer)))
    rows.append(("GlobalPool", (x.shape[1],), 0))
    rows.append(("Linear", (2,), count_params(m.head)))
    return rows
