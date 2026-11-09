"""Multimodal models (chapter: Multimodal Models).

Every experiment uses data whose structure is known in advance: small images of a coloured shape with a two-word caption
(a contrastive image-text model trained on 12 of the 16 colour-shape combinations and tested on all 16), object-existence
questions with random and similar negatives, word and character error rates of Vietnamese transcripts with and without
tone marks, classifier-free guidance on a mixture whose components are known, and reading order on generated two-column
pages. Requires numpy and torch.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def clip_loss(img, txt, logit_scale):
    """Symmetric contrastive loss of a batch of (image, caption).

    img, txt: (B, d) embeddings; pair i is (img[i], txt[i]).
    """
    import torch
    import torch.nn.functional as F
    img = F.normalize(img, dim=1)
    txt = F.normalize(txt, dim=1)
    logits = logit_scale.exp() * img @ txt.T     # (B, B)
    labels = torch.arange(len(img))
    loss_i = F.cross_entropy(logits, labels)     # image -> text
    loss_t = F.cross_entropy(logits.T, labels)   # text -> image
    return (loss_i + loss_t) / 2


def zero_shot(img_emb, class_txt_emb):
    """Class of each image: the caption with the highest cosine."""
    import torch.nn.functional as F
    img = F.normalize(img_emb, dim=1)
    txt = F.normalize(class_txt_emb, dim=1)
    return (img @ txt.T).argmax(dim=1)


def visual_tokens(h, w, patch=14, tile=None):
    """Tokens a ViT-based encoder produces for an h x w image.

    tile=None: one pass at h x w; tile=t: t x t crops plus
    one downscaled overview of the whole image.
    """
    if tile is None:
        return math.ceil(h / patch) * math.ceil(w / patch)
    per_tile = (tile // patch) ** 2
    n_tiles = math.ceil(h / tile) * math.ceil(w / tile)
    return (n_tiles + 1) * per_tile


def edit_distance(ref, hyp):
    """Minimum substitutions + deletions + insertions."""
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1,                 # deletion
                      d[j - 1] + 1,             # insertion
                      prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


def guided_eps(eps_cond, eps_uncond, w):
    """Classifier-free guidance: push away from unconditional."""
    return (1 + w) * eps_cond - w * eps_uncond


def xy_cut(boxes, gap_y, gap_x):
    """Reading order of (x0, y0, x1, y1) boxes, recursive X-Y cut."""
    if len(boxes) <= 1:
        return list(boxes)
    for axis, gap in ((1, gap_y), (0, gap_x)):   # rows first
        parts = _split(boxes, axis, gap)
        if len(parts) > 1:
            return [b for p in parts for b in xy_cut(p, gap_y, gap_x)]
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def _split(boxes, axis, gap):
    """Groups split by an empty band at least gap wide on axis."""
    lo, hi = axis, axis + 2
    order = sorted(boxes, key=lambda b: b[lo])
    groups, end = [[order[0]]], order[0][hi]
    for b in order[1:]:
        if b[lo] - end >= gap:
            groups.append([])
        groups[-1].append(b)
        end = max(end, b[hi])
    return groups


# ---------------------------------------------- shared helpers
def one_thread():
    from aiguide.generative import one_thread as ot
    return ot()


def _mlp(i, o, h=128):
    from torch import nn
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


# ---------------------------------------------- section 1: a small contrastive image-text model
COLORS = ("red", "green", "blue", "yellow")
SHAPES = ("square", "cross", "hbar", "vbar")
RGB = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=float)
HELD_OUT = tuple((k, k) for k in range(4))      # red square, green cross, blue hbar, yellow vbar


def _templates() -> np.ndarray:
    t = np.zeros((4, 4, 4))
    t[0, :3, :3] = 1                             # square 3x3
    t[1, 1, :3] = 1                              # cross
    t[1, :3, 1] = 1
    t[2, 1, :4] = 1                              # horizontal bar
    t[3, :4, 1] = 1                              # vertical bar
    return t


def make_images(colors, shapes, noise: float = 0.15, seed: int = 0) -> np.ndarray:
    """8 x 8 RGB images, each with one shape of a given colour at a random position, plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    T = _templates()
    n = len(colors)
    X = np.zeros((n, 3, 8, 8))
    for i, (c, s) in enumerate(zip(colors, shapes)):
        r, q = rng.integers(0, 5, 2)
        X[i, :, r:r + 4, q:q + 4] = RGB[c][:, None, None] * T[s][None]
    X += rng.normal(0, noise, X.shape)
    return X.reshape(n, -1)


def combos(held_out=HELD_OUT):
    seen = [(c, s) for c in range(4) for s in range(4) if (c, s) not in held_out]
    return seen, list(held_out)


class TextEncoder:
    """Bag of word embeddings (colour word, shape word) followed by a small MLP."""

    def __init__(self, d: int = 16):
        import torch
        from torch import nn
        self.emb = nn.Embedding(8, 32)
        self.head = _mlp(32, d, 64)
        self.params = list(self.emb.parameters()) + list(self.head.parameters())
        self.torch = torch

    def __call__(self, tokens):
        return self.head(self.emb(tokens).mean(dim=1))


def train_clip(steps: int = 3000, lr: float = 2e-3, d: int = 16, per_combo: int = 4, seed: int = 0) -> dict:
    """Train image MLP + text encoder with clip_loss on the 12 seen combinations. Each batch holds per_combo images of
    every seen combination with distinct positions and noise; captions repeat, so the target of an image is spread
    evenly over the copies of its caption (and vice versa) to avoid false negatives."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    seen, _ = combos()
    with one_thread():
        torch.manual_seed(seed)
        img_enc = _mlp(192, d)
        txt_enc = TextEncoder(d)
        logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        opt = torch.optim.Adam(list(img_enc.parameters()) + txt_enc.params + [logit_scale], lr=lr)
        cs = [c for c, _ in seen] * per_combo
        ss = [s for _, s in seen] * per_combo
        tokens = torch.tensor([[c, 4 + s] for c, s in zip(cs, ss)])
        same = torch.tensor([[a == b for b in zip(cs, ss)] for a in zip(cs, ss)], dtype=torch.float32)
        target = same / same.sum(1, keepdim=True)
        losses = []
        for step in range(steps):
            X = torch.tensor(make_images(cs, ss, seed=seed * 100000 + step), dtype=torch.float32)
            zi = F.normalize(img_enc(X), dim=1)
            zt = F.normalize(txt_enc(tokens), dim=1)
            logits = logit_scale.clamp(max=math.log(100)).exp() * zi @ zt.T
            loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return {"img": img_enc, "txt": txt_enc, "scale": float(logit_scale.detach().exp()), "losses": losses}


def _caption_embeddings(model, pairs):
    import torch
    with torch.no_grad():
        return model["txt"](torch.tensor([[c, 4 + s] for c, s in pairs]))


def clip_eval(steps: int = 3000, n_test: int = 400, seed: int = 0) -> dict:
    """Zero-shot accuracy on seen and unseen combinations (16-way captions), shape-only prompts (one word vs the
    average over the four colours), the modality gap, and object-existence questions answered by a cosine threshold."""
    import torch
    import torch.nn.functional as F
    m = train_clip(steps=steps, seed=seed)
    all16 = [(c, s) for c in range(4) for s in range(4)]
    seen, unseen = combos()
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, 16, n_test * 16)
    cs = [all16[i][0] for i in idx]
    ss = [all16[i][1] for i in idx]
    X = torch.tensor(make_images(cs, ss, seed=seed + 2), dtype=torch.float32)
    with torch.no_grad():
        zi = F.normalize(m["img"](X), dim=1)
        zt = F.normalize(_caption_embeddings(m, all16), dim=1)
        pred = zero_shot(zi, zt).numpy()
        true = np.array(idx)
        is_unseen = np.array([(c, s) in unseen for c, s in zip(cs, ss)])
        out = {"acc_seen": float((pred == true)[~is_unseen].mean()), "acc_unseen": float((pred == true)[is_unseen].mean()),
               "scale": m["scale"], "loss_last": float(np.mean(m["losses"][-200:])),
               "unseen_color_ok": float((pred // 4 == true // 4)[is_unseen].mean()),
               "unseen_shape_ok": float((pred % 4 == true % 4)[is_unseen].mean())}
        # shape-only prompts
        one_word = F.normalize(m["txt"].head(m["txt"].emb(torch.tensor([[4 + s] for s in range(4)])).mean(1)), dim=1)
        ens = torch.stack([F.normalize(_caption_embeddings(m, [(c, s) for c in range(4)]), dim=1).mean(0) for s in range(4)])
        sh = np.array(ss)
        out["shape_one_word"] = float((zero_shot(zi, one_word).numpy() == sh).mean())
        out["shape_ensemble"] = float((zero_shot(zi, ens).numpy() == sh).mean())
        # modality gap: distance between the centroids of normalized image and caption embeddings
        zt_per_img = zt[true]
        out["gap"] = float((zi.mean(0) - zt.mean(0)).norm())
        out["cos_pair"] = float((zi * zt_per_img).sum(1).mean())
        out["cos_img_img"] = float((zi[:500] @ zi[500:1000].T).mean())
        out["cos_txt_txt"] = float((zt @ zt.T)[~torch.eye(16, dtype=torch.bool)].mean())
        # object existence: "is there a <colour> <shape>?" -> yes if cosine >= threshold
        S = (zi @ zt.T).numpy()
        pos = S[np.arange(len(true)), true]
        ci, si = true // 4, true % 4
        rand_neg, adv_neg = [], []
        for k in range(len(true)):
            others = [j for j in range(16) if j != true[k]]
            r = others[rng.integers(0, 15)]
            similar = [j for j in others if j // 4 == ci[k] or j % 4 == si[k]]
            a = similar[rng.integers(0, len(similar))]
            rand_neg.append(S[k, r])
            adv_neg.append(S[k, a])
        rand_neg, adv_neg = np.array(rand_neg), np.array(adv_neg)
        th = float(np.quantile(pos, 0.05))       # threshold that answers "yes" to 95% of true objects
        out["exist"] = {"threshold": th, "recall": float((pos >= th).mean()),
                        "false_yes_random": float((rand_neg >= th).mean()),
                        "false_yes_similar": float((adv_neg >= th).mean())}
    return out


def clip_loss_example() -> dict:
    """Symmetric loss for a hand-made 3 x 3 cosine matrix at temperature 0.1."""
    import torch
    S = torch.tensor([[0.9, 0.3, 0.1], [0.2, 0.8, 0.5], [0.4, 0.6, 0.7]])
    lab = torch.arange(3)
    li = torch.nn.functional.cross_entropy(S / 0.1, lab, reduction="none")
    lt = torch.nn.functional.cross_entropy(S.T / 0.1, lab, reduction="none")
    return {"row": li.tolist(), "col": lt.tolist(), "loss_i": float(li.mean()), "loss_t": float(lt.mean()),
            "loss": float((li.mean() + lt.mean()) / 2)}


# ---------------------------------------------- section 2: visual token budgets
KV_BYTES_PER_TOKEN = 524288                     # the 6.7B model of the LLM inference chapter (FP16)
N_PARAMS = 6.7e9


def token_table() -> dict:
    rows = {"224": visual_tokens(224, 224), "336": visual_tokens(336, 336), "672": visual_tokens(672, 672),
            "doc_tiled": visual_tokens(1344, 1008, tile=336)}
    return {k: {"tokens": v, "kv_mb": v * KV_BYTES_PER_TOKEN / 1e6, "prefill_tflop": 2 * N_PARAMS * v / 1e12}
            for k, v in rows.items()}


# ---------------------------------------------- section 3: speech
def mel(f: float) -> float:
    return 2595 * math.log10(1 + f / 700)


def wer(ref: str, hyp: str) -> float:
    r = ref.split()
    return edit_distance(r, hyp.split()) / len(r)


def cer(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / len(ref)


def strip_tones(s: str) -> str:
    import unicodedata
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


REF = "tôi muốn hoàn tiền đơn hàng này"
HYPS = {"no_tones": "toi muon hoan tien don hang nay", "one_word": "tôi muốn hoàn tiền đơn hàng nầy",
        "ins_del": "tôi muốn hoàn tiền cho đơn này"}


def error_rates() -> dict:
    out = {}
    for k, h in HYPS.items():
        out[k] = {"wer": wer(REF, h), "cer": cer(REF, h), "wer_stripped": wer(strip_tones(REF), strip_tones(h)),
                  "words": edit_distance(REF.split(), h.split()), "chars": edit_distance(REF, h)}
    out["ref_chars"] = len(REF)
    return out


def speech_frames(seconds: float = 30.0, sr: int = 16000, win_ms: float = 25.0, hop_ms: float = 10.0) -> dict:
    n = int(seconds * sr)
    win, hop = int(sr * win_ms / 1000), int(sr * hop_ms / 1000)
    return {"samples": n, "win": win, "hop": hop, "frames": n // hop, "frames_valid": 1 + (n - win) // hop,
            "encoder_positions": n // hop // 2}


# ---------------------------------------------- section 4: classifier-free guidance on a known mixture
def cfg_experiment(ws=(-1.0, 0.0, 1.0, 4.0), sigma: float = 0.5, T: int = 200, steps: int = 8000, lr: float = 2e-3,
                   batch: int = 256, n_train: int = 5000, p_uncond: float = 0.1, n_samples: int = 4000,
                   seed: int = 0) -> dict:
    """Conditional DDPM on 8 Gaussian components with the centres of the generative-models chapter but a larger standard
    deviation sigma, so neighbouring components overlap; the condition is the component. The label is replaced by a null
    token with probability p_uncond during training. For each guidance weight w, sample n_samples points (spread evenly
    over the 8 requested components) and measure the share whose nearest centre is the requested one (adherence) and
    the mean distance to the requested centre. The same two numbers for the true distribution are computed by Monte
    Carlo (adherence) and in closed form (mean distance sigma * sqrt(pi/2))."""
    import torch
    from aiguide.generative import CENTERS, ddpm_loss, mlp
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 8, n_train)
    X = CENTERS[lab] + rng.normal(0, sigma, (n_train, 2))
    betas = np.linspace(1e-4, 0.05, T)
    yt = rng.integers(0, 8, 400000)
    St = CENTERS[yt] + rng.normal(0, sigma, (400000, 2))
    true_adh = float((np.argmin(((St[:, None, :] - CENTERS[None]) ** 2).sum(-1), axis=1) == yt).mean())
    out = {"true_spread": sigma * math.sqrt(math.pi / 2), "true_adherence": true_adh,
           "true_radius": float(np.sqrt((St ** 2).sum(1)).mean())}
    with one_thread():
        torch.manual_seed(seed)
        net = mlp(2 + 8 + 9, 2)
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0]) * math.pi

        def eps(xt, t, y):
            tt = (t.float() / T).unsqueeze(-1) * freqs
            return net(torch.cat([xt, torch.sin(tt), torch.cos(tt), torch.nn.functional.one_hot(y, 9).float()], -1))

        ab = torch.tensor(np.cumprod(1 - betas), dtype=torch.float32)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(lab)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            i = torch.randint(0, n_train, (batch,), generator=g)
            y = torch.where(torch.rand(batch, generator=g) < p_uncond, torch.full((batch,), 8), Yt[i])
            loss = ddpm_loss(lambda xt, t: eps(xt, t, y), Xt[i], ab)
            opt.zero_grad()
            loss.backward()
            opt.step()
        alphas = 1 - betas
        abn = np.cumprod(alphas)
        y = torch.arange(8).repeat_interleave(n_samples // 8)
        null = torch.full_like(y, 8)
        for w in ws:
            torch.manual_seed(seed + 7)
            x = torch.randn(len(y), 2)
            with torch.no_grad():
                for t in range(T - 1, -1, -1):
                    tt = torch.full((len(y),), t)
                    e = guided_eps(eps(x, tt, y), eps(x, tt, null), w)
                    x = (x - betas[t] / math.sqrt(1 - abn[t]) * e) / math.sqrt(alphas[t])
                    if t > 0:
                        x = x + math.sqrt(betas[t]) * torch.randn_like(x)
            S = x.numpy().astype(float)
            req = CENTERS[y.numpy()]
            nearest = np.argmin(((S[:, None, :] - CENTERS[None]) ** 2).sum(-1), axis=1)
            ok = nearest == y.numpy()
            dist = np.sqrt(((S - req) ** 2).sum(1))
            out[w] = {"adherence": float(ok.mean()), "spread": float(dist.mean()),
                      "radius": float(np.sqrt((S ** 2).sum(1)).mean())}
    return out


def latent_ratio(h: int = 512, f: int = 8, c: int = 4) -> dict:
    pixels = h * h * 3
    latent = (h // f) ** 2 * c
    return {"pixels": pixels, "latent": latent, "ratio": pixels / latent}


# ---------------------------------------------- section 5: reading order of two-column pages
def make_page(rng, gutter: float, middle: bool) -> tuple:
    """Title, two columns of text lines with ragged right edges, optionally a full-width paragraph in the middle that
    splits both columns. Returns boxes (x0, y0, x1, y1) and the true reading order (indices)."""
    boxes, order = [], []

    def add(b):
        boxes.append(b)
        order.append(len(boxes) - 1)

    add((80, 60, 920, 90))                                   # title
    x_left, mid = 80, 500
    y = 120
    blocks = [(y, y + 20 * int(rng.integers(8, 15)))]
    if middle:
        y_mid = blocks[0][1] + 15
        blocks.append((y_mid + 3 * 22 + 15, y_mid + 3 * 22 + 15 + 20 * int(rng.integers(6, 12))))
    for bi, (y0, y1) in enumerate(blocks):
        for col in (0, 1):
            x0 = x_left if col == 0 else mid + gutter / 2
            x1 = mid - gutter / 2 if col == 0 else 920
            yy = y0 + (0 if col == 0 else float(rng.uniform(-4, 4)))   # baselines nearly aligned across columns
            while yy + 16 <= y1:
                add((x0, yy, x1 - float(rng.uniform(0, 40)), yy + 16))
                yy += 20
        if middle and bi == 0:
            for k in range(3):                                # full-width paragraph
                add((80, y1 + 15 + 22 * k, 920 - float(rng.uniform(0, 40)), y1 + 15 + 22 * k + 16))
    return boxes, order


def kendall_distance(pred, true) -> float:
    pos = {b: i for i, b in enumerate(pred)}
    p = [pos[b] for b in true]
    n = len(p)
    disc = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
    return disc / (n * (n - 1) / 2)


def reading_order_experiment(pages: int = 200, seed: int = 0, gap_y: float = 8, gap_x: float = 15) -> dict:
    """Compare sorting by (y, x) with xy_cut on generated pages, for wide and narrow gutters, with and without a
    full-width paragraph in the middle."""
    rng = np.random.default_rng(seed)
    out = {}
    for gutter in (40.0, 10.0):
        for middle in (False, True):
            ex_n = ex_x = 0
            kd_n = kd_x = 0.0
            for _ in range(pages):
                boxes, order = make_page(rng, gutter, middle)
                true = [boxes[i] for i in order]
                naive = sorted(boxes, key=lambda b: (b[1], b[0]))
                xy = xy_cut(boxes, gap_y, gap_x)
                ex_n += naive == true
                ex_x += xy == true
                kd_n += kendall_distance(naive, true)
                kd_x += kendall_distance(xy, true)
            out[(gutter, middle)] = {"exact_naive": ex_n / pages, "exact_xy": ex_x / pages,
                                     "kendall_naive": kd_n / pages, "kendall_xy": kd_x / pages}
    return out
