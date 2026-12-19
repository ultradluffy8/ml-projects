# Breast cancer detection (Wisconsin dataset)
# Goal: classify tumours as malignant or benign.
# Here recall on malignant matters most: missing a cancer is worse than a false alarm.

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score, recall_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)

cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target   # in sklearn: 0 = malignant, 1 = benign
print("Shape:", X.shape)
print("Missing values:", X.isnull().sum().sum())
print("Malignant:", (y == 0).sum(), " Benign:", (y == 1).sum())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# logistic regression needs scaling, so use a pipeline (avoids leaking test data into the scaler)
log_pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
log_grid = GridSearchCV(log_pipe, {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=5, scoring="recall_macro")
log_grid.fit(X_train, y_train)
print("\nLogReg best params:", log_grid.best_params_, " CV score:", round(log_grid.best_score_, 3))

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    {"n_estimators": [100, 300], "max_depth": [3, 5, None], "min_samples_leaf": [1, 3]},
    cv=5, scoring="recall_macro")
rf_grid.fit(X_train, y_train)
print("RF best params:", rf_grid.best_params_, " CV score:", round(rf_grid.best_score_, 3))

final = {"Logistic Regression": log_grid.best_estimator_, "Random Forest": rf_grid.best_estimator_}
rows = []
for name, model in final.items():
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    rows.append({
        "model": name,
        "ROC AUC": round(roc_auc_score(y_test, proba), 3),
        "malignant recall": round(recall_score(y_test, pred, pos_label=0), 3),
        "accuracy": round((pred == y_test).mean(), 3),
    })
print("\nTest results:")
print(pd.DataFrame(rows).to_string(index=False))

best_name = max(rows, key=lambda r: (r["malignant recall"], r["ROC AUC"]))["model"]
best = final[best_name]
print("\nChosen model:", best_name)
print(classification_report(y_test, best.predict(X_test), target_names=cancer.target_names))

ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, display_labels=cancer.target_names)
plt.title(f"Confusion matrix - {best_name}")
plt.tight_layout(); plt.savefig("images/confusion_matrix.png", dpi=120); plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
for name, model in final.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_title("ROC curves")
plt.tight_layout(); plt.savefig("images/roc_curves.png", dpi=120); plt.close()

# what if we lower the threshold so we catch more malignant cases?
proba_benign = best.predict_proba(X_test)[:, 1]
print("\nThreshold on P(benign) vs malignant recall / benign flagged as malignant:")
for t in [0.5, 0.6, 0.7, 0.8]:
    pred_t = (proba_benign >= t).astype(int)
    rec = recall_score(y_test, pred_t, pos_label=0)
    false_alarms = ((pred_t == 0) & (y_test == 1)).sum()
    print(f"  threshold {t}: malignant recall = {rec:.3f}, false alarms = {false_alarms}")
