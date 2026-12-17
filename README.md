# Customer Churn Predictor

![CI](https://github.com/youssefHosni/data-science-portfolio-template/actions/workflows/ci.yml/badge.svg)

**Predicts which customers of a subscription business are likely to cancel
next month, so the retention team can call them first.** Random forest on
customer data, compared with a baseline, with a Streamlit demo. On the test
set it ranks customers far better than the baseline (ROC AUC 0.815 against
0.498).

> This is the companion template of *Data Science Portfolio for Success, 2nd
> Edition* by Youssef Hosni. Fork it, replace the demo data with your own, and
> rewrite this README for your project. The headings below are the ones the
> book recommends (Chapter 6 and Appendix A).

**Try it:** [link to your deployed demo]. To run it locally, see
[How to run it](#how-to-run-it).

## Project overview

A subscription business loses customers every month. Calling every customer is
too expensive, so the retention team needs a ranked list of who is most likely
to leave. Goal: rank customers by churn risk better than the current rule of
thumb.

## Data

The template uses generated demo data (`src/portfolio_template/data.py`,
2,000 customers): tenure in months, monthly charges, support calls in the last
quarter and contract type, plus a `churned` label. Replace it with real data
and say here where it comes from, how you collected it, its license, and what
you cleaned.

## Method

1. Split the data 75/25, stratified by the label.
2. Baseline: a classifier that guesses at the class rate (`DummyClassifier`).
3. Model: one-hot encoded contract type + random forest (200 trees, depth 6).
4. Metrics: F1 and ROC AUC on the test set, because the business needs a good
   ranking more than a good threshold.

## Results

| Model | F1 | ROC AUC |
|---|---|---|
| Baseline | 0.487 | 0.498 |
| Random forest | 0.736 | 0.815 |

The model ranks customers far better than guessing. What it means for the
business, and what it doesn't solve yet, goes here.

## How to run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # create the environment
uv run python -m portfolio_template.train  # train, evaluate, save model
uv run streamlit run app/streamlit_app.py  # open the demo
uv run pytest                              # run the tests
```

## Project structure

```
app/            Streamlit demo
data/           raw data (not in Git)
docs/           decision log
models/         trained model and metrics (not in Git)
notebooks/      exploration notebooks
src/            the project's code, importable and tested
tests/          pytest tests
.github/        CI workflow (Ruff and pytest on every push)
pyproject.toml  project and dependencies; uv.lock has the exact versions
outputs/        the book's recorded runs (delete it in your project)
```

## How AI tools were used

Say which parts an AI assistant wrote or reviewed, and how you checked them.

## Next steps

What you would do with more time: real data, a cost-based threshold,
monitoring for drift.

## License

MIT
