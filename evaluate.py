"""Extra evaluation for the slides: baselines, 5-fold CV and permutation importance.

Run inside the container:  sudo docker exec loan-dashboard python evaluate.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "data" / "loan_data_set.csv").dropna(subset=["Loan_Status"])
y = df["Loan_Status"].map({"Y": 1, "N": 0})
X = df.drop(columns=["Loan_ID", "Loan_Status"])
# same split as train_model.py
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

model = joblib.load(BASE_DIR / "loan_model.joblib")
all_models = joblib.load(BASE_DIR / "all_models.joblib")

print(f"Test rows: {len(y_test)} (Y={int(y_test.sum())}, N={int((1 - y_test).sum())})")
print(f"Baseline, always approve:        {accuracy_score(y_test, np.ones(len(y_test))):.4f}")
# missing credit history counts as good, the most frequent value
rule = X_test["Credit_History"].fillna(1).values
print(f"Baseline, approve if credit = 1: {accuracy_score(y_test, rule):.4f}")
print(f"Best model on test split:        {accuracy_score(y_test, model.predict(X_test)):.4f}")

print("\nPermutation importance (accuracy drop in points, 30 repeats):")
result = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=42, scoring="accuracy")
for i in np.argsort(-result.importances_mean):
    print(f"  {X.columns[i]:18s} {result.importances_mean[i] * 100:6.2f} +- {result.importances_std[i] * 100:.2f}")

print("\n5-fold stratified CV accuracy (SMOTE runs inside each fold):")
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, pipeline in all_models.items():
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"  {name:20s} {scores.mean() * 100:.1f} +- {scores.std() * 100:.1f}")
