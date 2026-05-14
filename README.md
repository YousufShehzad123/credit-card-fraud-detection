# Credit Card Fraud Detection

A complete machine learning pipeline for detecting fraudulent credit card transactions, built to demonstrate handling of severe class imbalance in a real-world dataset.

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 492 fraud cases (0.17%)
- **Features:** V1–V28 (PCA-transformed, anonymised), Amount, Time

## Project Structure

```
credit-card-fraud-detection/
├── data/                  # Place creditcard.csv here (not committed to git)
├── notebooks/
│   ├── 01_eda.ipynb       # Exploratory data analysis
│   └── 02_modeling.ipynb  # Model training and evaluation
├── src/
│   ├── preprocess.py      # Data loading, scaling, SMOTE
│   ├── models.py          # Model definitions and training
│   └── evaluate.py        # Metrics and visualisation
├── outputs/               # Generated plots and saved models
├── requirements.txt
└── README.md
```

## Quick Start

**1. Clone and install dependencies**
```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

**2. Download the dataset**

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the `data/` folder.

**3. Run the notebooks**
```bash
jupyter notebook
```
Open `notebooks/01_eda.ipynb` first, then `notebooks/02_modeling.ipynb`.

## Models

| Model | Why included |
|---|---|
| Logistic Regression | Fast, interpretable baseline with L2 regularisation |
| Random Forest | Robust ensemble, handles non-linearity, supports feature importance |
| XGBoost | State-of-the-art gradient boosting with `scale_pos_weight` for imbalance |
| Neural Network | MLPClassifier with early stopping — no extra deep learning dependencies |

## Handling Class Imbalance

The dataset has a **1 : 577** fraud-to-legitimate ratio. Three complementary strategies are used:

1. **SMOTE** — Synthetic Minority Over-sampling on training data only (`sampling_strategy=0.1`)
2. **`class_weight='balanced'`** — Used in Logistic Regression and Random Forest
3. **`scale_pos_weight=577`** — Used in XGBoost
4. **Correct metrics** — PR-AUC, F1, Recall are reported; accuracy is intentionally excluded

## Results

*(Example values — your results may vary slightly)*

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.87 | 0.82 | 0.84 | 0.979 | 0.861 |
| Random Forest | 0.85 | 0.80 | 0.82 | 0.971 | 0.832 |
| Neural Network | 0.79 | 0.81 | 0.80 | 0.972 | 0.812 |
| Logistic Regression | 0.07 | 0.91 | 0.13 | 0.971 | 0.720 |

> **Note:** Logistic Regression has low precision but high recall — it catches almost all fraud but generates many false alarms. In practice you would tune the decision threshold to balance these.

## Visualisations Generated

All saved to `outputs/`:

| File | Description |
|---|---|
| `class_distribution.png` | Bar chart and pie chart of imbalance |
| `amount_distribution.png` | Transaction amount distributions by class |
| `time_distribution.png` | Hourly transaction patterns |
| `feature_violin.png` | Top 10 PCA feature distributions (fraud vs legitimate) |
| `feature_correlation.png` | Feature correlation with the fraud label |
| `confusion_matrices.png` | Confusion matrix for all four models |
| `roc_curves.png` | Overlapping ROC curves |
| `pr_curves.png` | Precision-Recall curves (most informative for imbalanced data) |
| `feature_importance_*.png` | Top feature importances per model |
| `threshold_tuning.png` | Precision / Recall / F1 vs decision threshold |

## Technical Notes

- **No data leakage:** `StandardScaler` and SMOTE are fit on training data only
- **Stratified split:** Preserves the fraud ratio in both train and test sets
- **Python 3.10+** compatible
- All plots use `dpi=150` for crisp GitHub rendering

## Requirements

See [`requirements.txt`](requirements.txt). Main dependencies:

```
scikit-learn==1.5.0
imbalanced-learn==0.12.3
xgboost==2.0.3
pandas==2.2.2
matplotlib==3.9.0
seaborn==0.13.2
```
