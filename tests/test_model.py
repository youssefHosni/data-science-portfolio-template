from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from portfolio_template.data import FEATURES, TARGET, make_demo_data
from portfolio_template.predict import churn_probability
from portfolio_template.train import build_model, evaluate


def split():
    df = make_demo_data()
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.25, random_state=42)


def test_model_beats_the_baseline():
    X_train, X_test, y_train, y_test = split()
    baseline = DummyClassifier(strategy="stratified", random_state=42).fit(X_train, y_train)
    model = build_model(n_estimators=50).fit(X_train, y_train)
    assert (
        evaluate(model, X_test, y_test)["roc_auc"] > evaluate(baseline, X_test, y_test)["roc_auc"]
    )


def test_prediction_is_a_probability():
    X_train, _, y_train, _ = split()
    model = build_model(n_estimators=20).fit(X_train, y_train)
    customer = {
        "tenure_months": 3,
        "monthly_charges": 90.0,
        "support_calls": 4,
        "contract": "monthly",
    }
    assert 0.0 <= churn_probability(model, customer) <= 1.0
