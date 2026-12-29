# NEXUS: Credit Card Fraud Detection and Risk Analytics

A Streamlit dashboard that scores card transactions for fraud, compares two models and explains individual decisions with SHAP.

![Executive overview](docs/overview.png)

## The problem

Fraud is extremely rare in this data (about 0.17% of transactions). A model that labels everything "normal" would score about 99.83% accuracy on the test set and catch no fraud, so precision, recall and F1 matter far more than accuracy.

## Results

Held-out test set: 56,746 transactions, 95 of them fraud.

| Model | Precision | Recall | F1 | Accuracy | Frauds caught | False alarms | Training time |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.880 | 0.768 | 0.820 | 99.944% | 73 / 95 | 10 | 10.7 s |
| Logistic Regression | 0.888 | 0.747 | 0.811 | 99.942% | 71 / 95 | 9 | 0.6 s |

Random Forest scores slightly higher on F1, but the gap is only two frauds. Logistic Regression is the primary model because it trains much faster and its decisions are straightforward to explain.

## Method

- Duplicate rows removed before splitting.
- Stratified 60/20/20 train, validation and test split (`random_state=42`).
- `Time` and `Amount` standardised inside a scikit-learn pipeline, fitted on training data only.
- Class weighting to handle imbalance.
- Decision threshold chosen to maximise F1 on the validation set. The test set is used only for evaluation.

## Features

Executive overview, model comparison with precision-recall curves, single transaction scanner, fraud analytics, bulk CSV scoring with a downloadable report, and SHAP explanations.

## Run it

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`.
2. Install and train:

```bash
pip install -r requirements.txt
python models/train_model.py
```

3. Start the dashboard:

```bash
python -m streamlit run app/app.py
```

## Limitations

- `V1` to `V28` are anonymised PCA components, so explanations have no direct business meaning.
- The data covers only two days of transactions, and the split is random rather than time-based.
- Model scores are not calibrated probabilities. Class weighting inflates them, and the Logistic Regression threshold is very close to 1.
- Risk bands are simple cut-offs, not validated risk levels.
- This is a portfolio project, not a production fraud system.
