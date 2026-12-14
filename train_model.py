"""Step 1: Train the model.
Dataset: Breast Cancer Wisconsin (Diagnostic) - public UCI dataset, bundled with scikit-learn.
Run:  python train_model.py
"""
import json
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Features kept simple so the web form is short
FEATURES = [
    "mean radius", "mean texture", "mean perimeter",
    "mean area", "mean smoothness", "mean concavity",
]

# 1. Load data with Pandas
data = load_breast_cancer(as_frame=True)
df = data.frame[FEATURES + ["target"]]
print("Dataset shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
# In this dataset: 0 = malignant, 1 = benign
X, y = df[FEATURES], df["target"]

# 2. Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Compare two models
models = {
    "Logistic Regression": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
    "Random Forest": Pipeline([("scale", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
}
best_name, best_model, best_acc = None, None, 0
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name}: accuracy = {acc:.4f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, model, acc

# 4. Evaluate the best model
pred = best_model.predict(X_test)
print(f"\nBest model: {best_name}")
print(classification_report(y_test, pred, target_names=["malignant", "benign"]))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# 5. Save model + metadata (feature ranges are used by the web form)
joblib.dump(best_model, "model.joblib")
meta = {
    "model_name": best_name,
    "accuracy": round(best_acc, 4),
    "features": {f: {"min": float(X[f].min()), "max": float(X[f].max()), "mean": float(X[f].mean())} for f in FEATURES},
}
with open("model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("\nSaved model.joblib and model_meta.json")