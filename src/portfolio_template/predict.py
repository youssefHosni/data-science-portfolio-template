"""Load the saved model and score new customers."""

from pathlib import Path

import joblib
import pandas as pd

from portfolio_template.data import FEATURES

MODEL_PATH = Path("models/model.joblib")


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def churn_probability(model, customer: dict) -> float:
    """Probability (0-1) that one customer churns."""
    row = pd.DataFrame([customer], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])
