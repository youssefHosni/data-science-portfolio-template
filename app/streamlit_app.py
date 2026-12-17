"""A demo people can click: uv run streamlit run app/streamlit_app.py"""

import streamlit as st

from portfolio_template import train
from portfolio_template.predict import MODEL_PATH, churn_probability, load_model

st.title("Customer churn predictor")
st.caption("Portfolio template demo. The model was trained on generated data.")


@st.cache_resource
def get_model():
    # The trained model is not in Git (Chapter 6), so a fresh deploy trains it once.
    if not MODEL_PATH.exists():
        train.main([])
    return load_model()


model = get_model()

tenure = st.slider("Tenure (months)", 1, 72, 12)
charges = st.slider("Monthly charges", 15.0, 150.0, 70.0)
calls = st.slider("Support calls last quarter", 0, 10, 2)
contract = st.selectbox("Contract", ["monthly", "yearly", "two_year"])

p = churn_probability(
    model,
    {
        "tenure_months": tenure,
        "monthly_charges": charges,
        "support_calls": calls,
        "contract": contract,
    },
)
st.metric("Churn probability", f"{p:.0%}")
