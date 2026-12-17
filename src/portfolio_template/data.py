"""Load the project data.

The template ships a small generated dataset so that everything runs out of the box.
Replace `make_demo_data` with your own data: a CSV you collected, an API, a database query.
"""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "churned"
FEATURES = ["tenure_months", "monthly_charges", "support_calls", "contract"]


def make_demo_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate customer data for a churn example. Not real data: replace it with yours."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "tenure_months": rng.integers(1, 72, n_rows),
            "monthly_charges": rng.normal(65, 20, n_rows).clip(15, 150).round(2),
            "support_calls": rng.poisson(1.5, n_rows),
            "contract": rng.choice(["monthly", "yearly", "two_year"], n_rows, p=[0.55, 0.3, 0.15]),
        }
    )
    risk = (
        -1.0
        - 0.04 * df["tenure_months"]
        + 0.02 * df["monthly_charges"]
        + 0.45 * df["support_calls"]
        + df["contract"].map({"monthly": 1.2, "yearly": -0.3, "two_year": -1.2})
    )
    df[TARGET] = (rng.random(n_rows) < 1 / (1 + np.exp(-risk))).astype(int)
    return df


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read a CSV with the FEATURES and TARGET columns, or generate the demo data."""
    if path is None:
        return make_demo_data()
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return df
