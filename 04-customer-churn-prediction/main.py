# Customer churn prediction
# Goal: predict which customers will leave, so a retention team could contact them first.
# The data is imbalanced (far fewer churners than stayers), so accuracy alone is misleading.

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score

df = pd.read_csv("data/customers.csv")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Churn rate:", round(df["churn"].mean(), 3))
print("\nChurn rate by contract:")
print(df.groupby("contract")["churn"].mean().round(3))

df.groupby("contract")["churn"].mean().plot(kind="bar", title="Churn rate by contract", rot=0)
plt.ylabel("churn rate")
plt.tight_layout(); plt.savefig("images/churn_by_contract.png", dpi=120); plt.close()

X = df.drop(columns=["customer_id", "churn"])
y = df["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

num_cols = ["tenure_months", "support_calls", "monthly_charges"]
cat_cols = ["contract", "internet_service", "payment_method"]
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first"), cat_cols),
])

models = {
    "Logistic Regression": Pipeline([("prep", prep), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))]),
    "Random Forest": Pipeline([("prep", prep), ("clf", RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42))]),
}

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    rows.append({"model": name, "ROC AUC": round(roc_auc_score(y_test, proba), 3),
                 "precision": round(precision_score(y_test, pred), 3),
                 "recall": round(recall_score(y_test, pred), 3)})
print("\nTest results (churn = positive class):")
print(pd.DataFrame(rows).to_string(index=False))

# looking at logistic regression coefficients to see what drives churn
lr = models["Logistic Regression"]
names = lr.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
print("\nLogistic regression coefficients (positive = more churn):")
print(coef.round(2))
coef.plot(kind="barh", figsize=(7, 5), title="What pushes customers to churn?")
plt.tight_layout(); plt.savefig("images/coefficients.png", dpi=120); plt.close()

# default threshold is 0.5 but a business may prefer a different trade-off
proba = lr.predict_proba(X_test)[:, 1]
print("\nThreshold trade-off (logistic regression):")
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (proba >= t).astype(int)
    print(f"  threshold {t}: precision = {precision_score(y_test, p):.3f}, recall = {recall_score(y_test, p):.3f}, "
          f"customers flagged = {p.sum()}")
print("\nFull report (logistic regression, threshold 0.5):")
print(classification_report(y_test, lr.predict(X_test), target_names=["stayed", "churned"]))
