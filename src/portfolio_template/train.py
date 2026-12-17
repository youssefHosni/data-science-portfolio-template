"""Train the model, compare it with a baseline and save it.

uv run python -m portfolio_template.train                 # demo data
uv run python -m portfolio_template.train --data data/customers.csv
uv run --group tracking python -m portfolio_template.train --mlflow
"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from portfolio_template.data import FEATURES, TARGET, load_data

MODEL_PATH = Path("models/model.joblib")


def build_model(n_estimators: int = 200, max_depth: int = 6) -> Pipeline:
    encode = ColumnTransformer(
        [("contract", OneHotEncoder(handle_unknown="ignore"), ["contract"])],
        remainder="passthrough",
    )
    forest = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    return Pipeline([("encode", encode), ("model", forest)])


def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    return {
        "f1": round(f1_score(y, model.predict(X)), 3),
        "roc_auc": round(roc_auc_score(y, proba), 3),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="CSV file; the demo data is used if left out")
    parser.add_argument("--mlflow", action="store_true", help="log the run to MLflow")
    args = parser.parse_args(argv)

    df = load_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.25, random_state=42, stratify=df[TARGET]
    )

    baseline = DummyClassifier(strategy="stratified", random_state=42).fit(X_train, y_train)
    model = build_model().fit(X_train, y_train)
    results = {
        "baseline": evaluate(baseline, X_test, y_test),
        "model": evaluate(model, X_test, y_test),
    }

    print(f"{'':10}{'F1':>8}{'ROC AUC':>10}")
    for name, m in results.items():
        print(f"{name:10}{m['f1']:>8.3f}{m['roc_auc']:>10.3f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    Path("models/metrics.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {MODEL_PATH}")

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("portfolio-template")
        with mlflow.start_run():
            mlflow.log_params(model.named_steps["model"].get_params())
            mlflow.log_metrics({f"test_{k}": v for k, v in results["model"].items()})
        print("Logged the run to MLflow (mlflow.db)")


if __name__ == "__main__":
    main()
