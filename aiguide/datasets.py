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
