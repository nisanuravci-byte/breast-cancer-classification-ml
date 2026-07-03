# Breast Cancer Classification — End-to-End ML Pipeline

An end-to-end machine learning pipeline built on the `sklearn.datasets.load_breast_cancer`
dataset (569 samples, 30 numeric features derived from digitized FNA images of breast masses).

## What's in this notebook

- **EDA & quality checks** — missing value checks, IQR outlier inspection, correlation matrix,
  and boxplot comparisons between malignant and benign classes.
- **Preprocessing** — `StandardScaler` feature scaling and a stratified train/validation/test
  split, with the scaler fit only on training data to avoid leakage.
- **Dimensionality reduction** — PCA and LDA, with model performance compared across raw,
  PCA-reduced, and LDA-reduced feature spaces.
- **Modeling** — Logistic Regression, Decision Tree, Random Forest, Gaussian Naive Bayes, and
  XGBoost, evaluated on the validation and test sets with confusion matrices.
- **Interpretability** — SHAP analysis across feature spaces, with results framed around the
  clinical cost of false negatives (missed malignant cases).

## Running it

```bash
pip install -r requirements.txt
jupyter notebook breast_cancer_ml_project.ipynb
```
