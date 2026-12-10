# Housing Price Classification

Predicting whether a house is **expensive** or not from the housing dataset, comparing several supervised ML models with scikit-learn.

## Approach
- One preprocessing pipeline for all models: numeric imputing + scaling, ordinal encoding for rating-type columns, one-hot encoding for the other categoricals
- Hyperparameter tuning with `GridSearchCV` and 5-fold `StratifiedKFold` (target is imbalanced, ~15% expensive)
- Models: Decision Tree, KNN, Logistic Regression, SVM, Random Forest, Gradient Boosting, HistGradientBoosting

## Results (accuracy on 20% hold-out split)

| Model | CV | Test |
|---|---|---|
| Decision Tree | 0.926 | 0.921 |
| KNN | 0.937 | 0.955 |
| Logistic Regression | 0.946 | 0.952 |
| SVM (rbf) | 0.953 | 0.973 |
| Random Forest | 0.949 | 0.966 |
| Gradient Boosting | 0.948 | 0.949 |
| HistGradientBoosting | 0.953 | 0.973 |

## Structure
```
multiple_models.ipynb          main notebook
Data_housing_competition/      train.csv, test.csv, data_description.txt
submissions/                   predictions on the test set, one csv per model
```

## Run
```
pip install -r requirements.txt
jupyter notebook multiple_models.ipynb
```
