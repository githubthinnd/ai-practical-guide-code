"""Synthetic datasets for the book's projects.

p01_churn: the customer churn table of project P01 (chapter: Python for Scientific Computing and
Reproducible Experiments). It is generated from a known model, so later chapters can compare what a
fitted model learns with the truth. One column carries information that would not be available at
prediction time; finding it is part of the project.
"""
import math
import random

REGIONS = ["north", "central", "south", "highlands"]
PLANS = ["basic", "standard", "premium"]


def p01_churn(n: int = 5000, seed: int = 2026) -> list[dict]:
    """Return n customers as dicts. Churn follows a logistic model of the observable features."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        region = rng.choices(REGIONS, weights=[0.35, 0.25, 0.30, 0.10])[0]
        plan = rng.choices(PLANS, weights=[0.5, 0.35, 0.15])[0]
        tenure = min(72, int(rng.expovariate(1 / 18)) + 1)                    # months
        spend = round(rng.lognormvariate(5.0 + 0.4 * PLANS.index(plan), 0.35), 2)   # thousand dong
        calls = min(10, int(rng.expovariate(1 / 1.2)))                          # last 90 days
        login = None if rng.random() < 0.05 else min(90, int(rng.expovariate(1 / 7)))
        z = (-1.2 - 0.04 * tenure + 0.35 * calls - 0.5 * PLANS.index(plan)
             + 0.03 * (login if login is not None else 30) + (0.4 if region == "highlands" else 0.0))
        churn = int(rng.random() < 1 / (1 + math.exp(-z)))
        # Recorded by the retention team after a customer asks to cancel: not known in advance.
        offer = int(rng.random() < (0.85 if churn else 0.03))
        rows.append({"customer_id": f"C{i:05d}", "region": region, "plan": plan, "tenure_months": tenure,
                     "monthly_spend": spend, "support_calls_90d": calls, "days_since_login": login,
                     "retention_offer": offer, "churn": churn})
    return rows


def to_dataframe(rows: list[dict]):
    """The same table as a pandas DataFrame with explicit dtypes."""
    import pandas as pd

    df = pd.DataFrame(rows)
    df["region"] = df["region"].astype("category")
    df["plan"] = pd.Categorical(df["plan"], categories=PLANS, ordered=True)
    df["days_since_login"] = df["days_since_login"].astype("Int64")
    return df


P03_KINDS = ["ok", "scratch", "spot"]


def p03_surfaces(n: int = 4000, seed: int = 2027, size: int = 32, defect_rate: float = 0.5,
                 contrast: float = 0.3, cells: int = 8):
    """Project P03: grayscale images of a textured product surface, some with one synthetic defect.

    The texture is smooth random noise (a cells x cells Gaussian field upsampled bilinearly) plus fine pixel noise.
    A defect is a thin bright scratch (a line segment) or a dark spot (a small disk) of the given contrast.
    Returns float32 arrays: images (n, size, size) in [0, 1], labels (n,) with 1 = defective, masks (n, size, size)
    with 1 on defect pixels, and kinds (n,) as indices into P03_KINDS. Everything follows from the seed.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    grid = np.linspace(0, cells - 1, size)
    i0 = np.clip(grid.astype(int), 0, cells - 2)
    t = (grid - i0)[:, None]
    images = np.empty((n, size, size), np.float32)
    masks = np.zeros((n, size, size), np.float32)
    kinds = np.zeros(n, np.int64)
    for i in range(n):
        g = rng.standard_normal((cells, cells)).astype(np.float32)
        rows = g[i0] * (1 - t) + g[i0 + 1] * t                       # bilinear: rows first
        field = rows[:, i0] * (1 - t.T) + rows[:, i0 + 1] * t.T
        img = 0.5 + 0.08 * field + 0.04 * rng.standard_normal((size, size)).astype(np.float32)
        if rng.random() < defect_rate:
            kind = 1 if rng.random() < 0.5 else 2
            if kind == 1:                                              # scratch: segment, width ~1 px
                cx, cy = rng.uniform(6, size - 6, 2)
                ang, half = rng.uniform(0, np.pi), rng.uniform(4, 8)
                ux, uy = np.cos(ang), np.sin(ang)
                along = (xx - cx) * ux + (yy - cy) * uy
                across = -(xx - cx) * uy + (yy - cy) * ux
                m = (np.abs(along) <= half) & (np.abs(across) <= 0.6)
                img = img + contrast * m
            else:                                                      # spot: disk of radius 1.5-3 px
                cx, cy = rng.uniform(4, size - 4, 2)
                r = rng.uniform(1.5, 3.0)
                m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
                img = img - contrast * m
            masks[i] = m
            kinds[i] = kind
        images[i] = np.clip(img, 0, 1)
    labels = (kinds > 0).astype(np.int64)
    return images, labels, masks, kinds
