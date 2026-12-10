# House Prices: Classification & Regression

Machine learning on the housing dataset (1,460 houses, 79 features), done as two tasks with scikit-learn:

1. **Classification**: predict whether a house is **expensive** or not (notebook in this repo)
2. **Regression**: predict the actual **sale price** ([Kaggle notebook](https://www.kaggle.com/code/omveersingh1420/housing-price))

## Approach
- Same preprocessing idea for both tasks: impute missing values, ordinal encoding for rating-type columns (quality, condition ...), one-hot encoding for the other categoricals
- Missing categorical values are filled with `'N_A'`, since a missing value here usually means the house doesn't have that feature (no garage, no basement)
- Classification: hyperparameter tuning with `GridSearchCV` and 5-fold `StratifiedKFold` (the target is imbalanced, only ~15% of houses are expensive)
- Regression: started from simple baselines (mean price, living area × $120), then decision tree, linear regression and gradient boosting on log(price)

## Results

All scores are on a 20% hold-out split.

### Classification (accuracy)

| Model | CV | Test |
|---|---|---|
| Decision Tree | 0.926 | 0.921 |
| KNN | 0.937 | 0.955 |
| Logistic Regression | 0.946 | 0.952 |
| SVM (rbf) | 0.953 | **0.973** |
| Random Forest | 0.949 | 0.966 |
| Gradient Boosting | 0.948 | 0.949 |
| HistGradientBoosting | 0.953 | **0.973** |

### Regression (sale price)

| Model | MAE ($) | MAPE (%) | R² |
|---|---|---|---|
| Dummy (always mean price) | 56,214 | 34.4 | 0.00 |
| Baseline (living area × $120) | 34,131 | 20.8 | 0.61 |
| Decision Tree (tuned) | 24,734 | 13.8 | 0.77 |
| Linear Regression | 18,335 | 10.9 | 0.88 |
| Gradient Boosting on log(price) | **14,164** | **7.8** | **0.92** |

Gradient boosting on log(price) gave the lowest error. House prices are right-skewed, so training on the log keeps a few very expensive houses from dominating the model.

## Structure
```
multiple_models.ipynb          classification notebook
Data_housing_competition/      train.csv, test.csv, data_description.txt
submissions/                   predictions on the test set, one csv per model
```
Regression notebook (Kaggle): https://www.kaggle.com/code/omveersingh1420/housing-price

## Run
```
pip install -r requirements.txt
jupyter notebook multiple_models.ipynb
```
