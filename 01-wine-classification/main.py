# Wine classification
# Goal: predict which of 3 cultivars a wine comes from using its chemical measurements.
# I wanted to see how much scaling matters for KNN and compare a few simple models.

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

wine = load_wine(as_frame=True)
X = wine.data
y = wine.target

# quick look at the data
print("Shape:", X.shape)
print("Missing values:", X.isnull().sum().sum())
print("Class counts:")
print(y.value_counts().sort_index())

# stratify so all 3 classes appear in train and test in the same proportion
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "KNN (no scaling)": KNeighborsClassifier(),
    "KNN (scaled)": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Logistic Regression (scaled)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(random_state=42),
}

# compare models with 5-fold cross validation on the training data only
print("\n5-fold CV accuracy (training set)")
cv_scores = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5)
    cv_scores[name] = scores
    print(f"{name:30s} mean = {scores.mean():.3f}  std = {scores.std():.3f}")

plt.figure(figsize=(8, 4))
plt.boxplot(list(cv_scores.values()))
plt.xticks(range(1, len(cv_scores) + 1), [n.replace(" (", "\n(") for n in cv_scores])
plt.ylabel("CV accuracy")
plt.title("Model comparison (5-fold CV)")
plt.tight_layout()
plt.savefig("images/cv_comparison.png", dpi=120)
plt.close()

# pick the best model by CV score and check it once on the test set
best_name = max(cv_scores, key=lambda n: cv_scores[n].mean())
best_model = models[best_name]
best_model.fit(X_train, y_train)
pred = best_model.predict(X_test)
print("\nBest model by CV:", best_name)
print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, target_names=wine.target_names))

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=wine.target_names)
plt.title(f"Confusion matrix - {best_name}")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=120)
plt.close()

# which features matter? use a random forest for importances
rf = RandomForestClassifier(random_state=42).fit(X_train, y_train)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
print("\nTop 5 features (random forest):")
print(imp.tail(5)[::-1].round(3))
imp.plot(kind="barh", figsize=(7, 5), title="Random forest feature importance")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=120)
plt.close()
