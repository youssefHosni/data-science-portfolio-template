# Decision log

One short entry per important decision: what you chose, what else you considered, and why.
Replace these entries with your own (Chapter 3).

## Metrics: F1 and ROC AUC

- **Chose:** F1 and ROC AUC on the test set.
- **Considered:** accuracy.
- **Why:** the retention team calls customers in order of risk, so the ranking matters more than one
  threshold, and accuracy looks good on unbalanced data even for a model that never predicts churn.

## Baseline: a classifier that guesses at the class rate

- **Chose:** `DummyClassifier(strategy="stratified")`.
- **Considered:** no baseline.
- **Why:** without it, a ROC AUC of 0.8 has nothing to be compared with.

## Model: random forest

- **Chose:** a random forest with 200 trees and depth 6.
- **Considered:** logistic regression.
- **Why:** a common default for tabular data that needs little tuning. The demo data is generated
  from a logistic formula, so logistic regression is the next comparison to add; keep the simpler
  model if the scores are close.
